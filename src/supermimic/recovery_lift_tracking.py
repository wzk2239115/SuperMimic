"""Replay alternatives for the micro-lift after a measured Q1 support handoff."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from supermimic.recovery_bridge_eval import deep_bridge_anchor
from supermimic.recovery_deep_teacher import INITIAL_HOLD_STEPS, deep_support_command
from supermimic.recovery_env import TARGET_STEP_RAD
from supermimic.recovery_micro_eval import current_target
from supermimic.recovery_token_actor import load_demonstration
from supermimic.robot import Q1Robot

BASELINE = "original_micro"
DEEP_ROUTE = "deep_route_lift"


@dataclass(frozen=True)
class TrackingSettings:
  # Number of recorded 50 Hz intervals to traverse in one simulation tick.
  rate: float = 1.0
  fade_entry_offset: bool = False
  blend_live_actor: bool = False
  limit_entry_rate: bool = False


TRACKING = {
  "track_absolute": TrackingSettings(),
  "track_absolute_slow": TrackingSettings(rate=0.65),
  "track_relative_fade": TrackingSettings(fade_entry_offset=True),
  "track_relative_fade_slow": TrackingSettings(rate=0.65, fade_entry_offset=True),
  "track_relative_fade_fast": TrackingSettings(rate=1.25, fade_entry_offset=True),
  "track_entry_ramp": TrackingSettings(fade_entry_offset=True, limit_entry_rate=True),
  "track_feedback_blend": TrackingSettings(
    fade_entry_offset=True, blend_live_actor=True
  ),
}
VARIANTS = (BASELINE, *TRACKING, DEEP_ROUTE)


@dataclass(frozen=True)
class LiftReference:
  targets: Tensor  # Entry setpoint followed by each post-action setpoint.
  actions: Tensor  # Source latent actions before tanh.

  @classmethod
  def load(cls, demo: Path, robot: Q1Robot) -> "LiftReference":
    recorded = load_demonstration(demo, robot, "cpu")
    rows = recorded.phase_rows[1]
    first, stop = int(rows[0]), int(rows[-1]) + 1
    with np.load(demo, allow_pickle=False) as data:
      targets = torch.as_tensor(data["joint_target_rad"], dtype=torch.float32)
    if targets.shape != recorded.actions.shape or not torch.isfinite(targets).all():
      raise ValueError("Expected a finite setpoint per recorded Q1 action")
    # The first standing sample's PRE-action target was produced by the last
    # micro action. No standing action is copied into the reference.
    return cls(targets[first : stop + 1].clone(), recorded.actions[first:stop].clone())


class LiftTracker:
  """One tracker per continuous episode. Call only during the micro phase."""

  def __init__(
    self, name: str, reference: LiftReference | None, *, deep_controller=None
  ):
    if name not in VARIANTS:
      raise ValueError(f"Unknown Q1 lift variant: {name}")
    if name in TRACKING and reference is None:
      raise ValueError("Tracking a lift needs the demonstration setpoints")
    if name == DEEP_ROUTE and deep_controller is None:
      raise ValueError("The calibrated lift needs the frozen deep-support controller")
    self.deep_controller = deep_controller if name == DEEP_ROUTE else None
    self.anchor = None
    self.settings = TRACKING.get(name)
    self.reference = reference
    self.tick = 0
    self.entry_offset: Tensor | None = None
    self.fade_ticks = len(reference.actions) if self.settings else 0

  @torch.inference_mode()
  def action(self, env, obs: Tensor, micro_policy) -> Tensor:
    if self.deep_controller is not None:
      teacher = self.deep_controller.teacher
      if self.anchor is None:
        self.anchor, _ = deep_bridge_anchor(env, teacher)
      # The prefix has already satisfied ten stable ticks. Begin the calibrated
      # rise at the end of its entry hold; the caller still counts all lift gates.
      command = deep_support_command(
        teacher, self.anchor, INITIAL_HOLD_STEPS + self.tick
      )
      self.tick += 1
      return self.deep_controller.deep(obs, command, current_target(env)[None])
    settings = self.settings
    if settings is None:
      return micro_policy.deterministic(obs)

    previous = current_target(env)
    reference = self.reference
    if self.entry_offset is None:
      self.entry_offset = previous - reference.targets[0]
      if settings.limit_entry_rate:
        # Smoothstep reaches a maximum slope of 1.5. Limit the fastest
        # offset correction to 0.8 rad/s (the micro-lift joint speed gate).
        distance = float(self.entry_offset.abs().max())
        self.fade_ticks = max(self.fade_ticks, math.ceil(1.5 * distance / (0.80 / 50)))

    self.tick += 1
    duration = len(reference.actions)
    phase = min(self.tick * settings.rate, duration)
    index = min(int(phase), duration - 1)
    target = reference.targets[index].lerp(reference.targets[index + 1], phase - index)
    if settings.fade_entry_offset:
      # Preserve this handoff's individual joint setpoints at entry, then remove
      # the displacement smoothly, ending at the demonstrated low crouch.
      u = min(self.tick * settings.rate / self.fade_ticks, 1.0)
      target = target + (1.0 - u * u * (3.0 - 2.0 * u)) * self.entry_offset

    lower, upper = env.robot.joint_limits.unbind(-1)
    target = target.clamp(lower, upper)
    movement = ((target - previous) / TARGET_STEP_RAD).clamp(-1.0, 1.0)
    if settings.blend_live_actor:
      # Mean the physical setpoint increments. Averages of latent network
      # outputs can overemphasize saturated actions.
      feedback = micro_policy.deterministic(obs)[0]
      feedback_target = (previous + TARGET_STEP_RAD * feedback.tanh()).clamp(
        lower, upper
      )
      feedback_movement = (feedback_target - previous) / TARGET_STEP_RAD
      movement = torch.lerp(movement, feedback_movement, 0.5)
    latent = movement.clamp(-0.9999999, 0.9999999).atanh()
    if not settings.blend_live_actor and settings.rate == 1.0 and self.tick <= duration:
      # Retain the exact command at a matching source state, including a
      # saturated joint whose unclipped latent cannot be inferred from angles.
      original = reference.actions[self.tick - 1]
      realized = (previous + TARGET_STEP_RAD * original.tanh()).clamp(lower, upper)
      latent = torch.where((realized - target).abs() <= 4e-7, original, latent)
    return latent.unsqueeze(0)
