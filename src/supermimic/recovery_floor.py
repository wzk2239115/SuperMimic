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


def posture_features(q: Tensor) -> Tensor:
  """Root height, body-frame vertical and mean-square-scaled joint angles."""
  w, x, y, z = q[:, 3:7].unbind(1)
  gravity = torch.stack(
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1
  )
  return torch.cat((q[:, 2:3] * 3, gravity, q[:, 7:29] / 22**0.5), 1)


def floor_difficulty(starts: RecoveryStarts) -> Tensor:
  """Rank settled starts by proximity to the demonstrated ground-to-support phase."""
  prefix = starts.pool(("demo_prefix",))
  samples = torch.linspace(
    0, len(prefix) - 1, min(len(prefix), 256), device=prefix.device
  ).long()
  states = posture_features(starts.states)
  return torch.cdist(states, states[prefix[samples]]).amin(dim=1)


@dataclass(frozen=True)
class FloorStartSampler:
  cumulative: Tensor

  @classmethod
  def build(
    cls, starts: RecoveryStarts, stage: str, difficulty: Tensor | None = None
  ) -> "FloorStartSampler":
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
        if difficulty is not None and name in floor and stage != "random_falls":
          # Keep 10% uniform within the class even in its easiest stage.
          fraction = {
            "stand_from_support": 0.25,
            "rise_from_support": 0.50,
            "link_floor_to_rise": 0.75,
          }[stage]
          close = rows[
            difficulty[rows].argsort()[: max(1, round(len(rows) * fraction))]
          ]
          weights[rows] *= 0.10
          weights[close] += 0.90 * share / len(close)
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


class GuidedFloorEnv(FloorRecoveryEnv):
  """Reward progress toward verified recovery postures, independent of world position and heading."""

  def set_reference(self, poses, progress):
    features = posture_features(poses)
    self.anchor_transpose = features.T.contiguous()
    self.anchor_norm = features.square().sum(1)
    self.progress = progress

  def reference_potential(self, q):
    x = posture_features(q)
    dist2 = (
      x.square().sum(1, keepdim=True)
      + self.anchor_norm
      - 2 * (x @ self.anchor_transpose)
    ).clamp_min(0)
    return (self.progress / (1 + 2 * dist2)).amax(1)

  @torch.no_grad()
  def step(self, action):
    before = self.reference_potential(self.simulator.qpos)
    obs, critic, reward, success, timeout = super().step(action)
    reward += 1.5 * (self.reference_potential(self.simulator.qpos) - before)
    return obs, critic, reward, success, timeout


def settling_sampler(starts: RecoveryStarts, focus: bool) -> FloorStartSampler:
  """Balance real post-lift entry states with complete floor episodes."""
  floor = [name for name in FLOOR_CLASSES if name in starts.labels]
  entries = [
    f"settle_{name}" for name in FLOOR_CLASSES if f"settle_{name}" in starts.labels
  ]
  if not floor or "demo_stand" not in starts.labels:
    raise ValueError(
      "Settling training requires floor starts and successful standing frames"
    )
  entry_share = (0.60 if focus else 0.35) if entries else 0.0
  weights = starts.states.new_zeros(len(starts.states))
  for labels, share in [
    (floor, 0.9 - entry_share),
    (entries, entry_share),
    (["demo_stand"], 0.10),
  ]:
    for label in labels:
      ids = starts.pool((label,))
      weights[ids] = share / (len(labels) * len(ids))
  cumulative = weights.cumsum(0)
  return FloorStartSampler(cumulative / cumulative[-1])


class SettlingFloorEnv(GuidedFloorEnv):
  """Shape the last part of recovery against the existing strict stand thresholds."""

  @torch.no_grad()
  def step(self, action):
    obs, critic, reward, success, timeout = super().step(action)
    state = self.simulator.state()
    h, up, _ = _crouch_features(self, state)
    elevated = ((h - 0.30) / 0.09).clamp(0, 1)
    # Positive credit vanishes when the pelvis is low or a non-foot link bears weight.
    feet = self.support_contacts[:, :2].all(-1) & ~self.support_contacts[:, 2]
    left_right = (self.foot_load_bw.amin(-1) / 0.08).clamp(0, 1)
    total = (self.foot_load_bw.sum(-1) / 0.60).clamp(0, 1)
    upright = ((up - 0.78) / 0.16).clamp(0, 1)
    speeds = torch.stack(
      (
        state[:, 29:32].norm(dim=-1) / 0.18,
        state[:, 32:35].norm(dim=-1) / 0.40,
        state[:, 35:57].abs().amax(-1) / 0.8,
      ),
      dim=-1,
    )
    quiet = 1 / (1 + speeds.square())
    quality = 0.35 * quiet.mean(-1) + 0.35 * quiet.amin(-1) + 0.30 * upright
    reward += 0.09 * elevated * feet * left_right * total * quality
    reward += 0.06 * (self.stand_count / self.stand_steps) + 15.0 * success
    return obs, critic, reward, success, timeout
