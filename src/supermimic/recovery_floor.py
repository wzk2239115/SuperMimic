"""Whole-body Q1 floor recovery with staged, class-balanced physical resets."""

from dataclasses import dataclass

import torch
from torch import Tensor

from supermimic.recovery_crouch import _crouch_features
from supermimic.recovery_env import RecoveryEnv
from supermimic.recovery_micro_lift import MicroLiftRecoveryEnv
from supermimic.recovery_starts import RecoveryStarts

FLOOR_CLASSES = ("face_up", "face_down", "left_side", "right_side", "folded", "other")
DEMO_CLASSES = ("demo_prefix", "demo_micro", "demo_stand")
# Absolute probabilities of floor, prefix, lift and stand resets. Within the
# floor share, each available orientation gets equal weight regardless of clip length.
RESET_MIXES = {
  "stand_from_support": (0.15, 0.05, 0.20, 0.60),
  "rise_from_support": (0.25, 0.15, 0.45, 0.15),
  "link_floor_to_rise": (0.45, 0.35, 0.15, 0.05),
  "random_falls": (0.80, 0.12, 0.05, 0.03),
}


@dataclass(frozen=True)
class FloorStartSampler:
  cumulative: Tensor

  @classmethod
  def build(cls, starts: RecoveryStarts, stage: str) -> "FloorStartSampler":
    floor = [name for name in FLOOR_CLASSES if name in starts.labels]
    if not floor:
      raise ValueError("Floor recovery requires independently generated floor starts")
    floor_weight, *demo_weights = RESET_MIXES[stage]
    weights = starts.states.new_zeros(len(starts.states))
    shares = dict.fromkeys(floor, floor_weight / len(floor))
    shares.update(zip(DEMO_CLASSES, demo_weights, strict=True))
    for name, share in shares.items():
      if name in starts.labels:
        rows = starts.pool((name,))
        weights[rows] = share / rows.numel()
    cumulative = weights.cumsum(dim=0)
    return cls(cumulative / cumulative[-1])

  def sample(self, count: int) -> Tensor:
    draws = torch.rand(count, device=self.cumulative.device)
    return torch.searchsorted(self.cumulative, draws, right=True)


class FloorRecoveryEnv(MicroLiftRecoveryEnv):
  """Free floor contacts during the rise, loaded feet and extended knees at finish."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.standing_goal = True
    self.knees = [
      7 + self.robot.joint_names.index(f"{side}_knee_joint")
      for side in ("left", "right")
    ]

  def _is_standing(self, state: Tensor) -> Tensor:
    loaded = (self.foot_load_bw.amin(dim=-1) >= 0.08) & (
      self.foot_load_bw.sum(dim=-1) >= 0.60
    )
    height, torso_up, knees = _crouch_features(self, state)
    return (
      RecoveryEnv._is_standing(self, state)
      & (height > 0.40)
      & (torso_up >= 0.94)
      & (knees < 0.60).all(dim=-1)
      & loaded
    )

  def _stand_potential(self, state: Tensor) -> Tensor:
    # Orientation gives lying and side-on starts progress before foot placement.
    # Leg extension matters later, after the pelvis clears the deep crouch.
    height = (state[:, 2] / self.nominal_height).clamp(0, 1)
    upright = (1 - state[:, 4:6].square().sum(dim=-1)).clamp(0, 1)
    extension = (1 - state[:, self.knees].clamp_min(0).mean(dim=-1) / 2.4).clamp(0, 1)
    return 0.52 * height + 0.28 * upright + 0.20 * height.square() * extension

  def _supported_progress(self) -> Tensor:
    # Moving from hand/elbow support to one, then two weight-bearing feet gets
    # progressively more credit without terminating legal rolling or bracing.
    load = self.foot_load_bw.clamp(0.0, 0.5)
    return load.sum(dim=-1) + load.amin(dim=-1)

  @torch.no_grad()
  def step(self, action: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    before = self._supported_progress()
    obs, critic, reward, success, timeout = super().step(action)
    reward += 0.35 * (self._supported_progress() - before)
    return obs, critic, reward, success, timeout
