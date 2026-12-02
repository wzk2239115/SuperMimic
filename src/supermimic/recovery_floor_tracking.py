"""Track the floor phase of an aligned Q1 demonstration in native simulation."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from supermimic.recovery_env import TARGET_STEP_RAD
from supermimic.recovery_micro_eval import current_target
from supermimic.recovery_token_actor import load_demonstration
from supermimic.robot import Q1Robot

FLOOR_TRACKING_BOUNDS = {
  "phase_rate": (0.75, 1.20),
  "phase_lock": (0.0, 1.0),
  "joint_gain": (0.0, 0.85),
  "tilt_gain": (-0.75, 0.75),
  "velocity_gain": (0.0, 0.065),
  "start_fraction": (0.0, 0.85),
}


@dataclass(frozen=True)
class FloorTrackingParams:
  """Reference frames per tick, phase coupling, position/tilt gains, velocity lead in s."""

  phase_rate: float = 1.0
  phase_lock: float = 0.0
  joint_gain: float = 0.0
  tilt_gain: float = 0.0
  velocity_gain: float = 0.0
  start_fraction: float = 0.0  # Fraction of the nominal prefix kept intact.

  def __post_init__(self):
    for k, (lo, hi) in FLOOR_TRACKING_BOUNDS.items():
      if not lo <= getattr(self, k) <= hi:
        raise ValueError(f"{k} must be finite and in [{lo}, {hi}]")


def _body_up(quat):
  """World up expressed in pelvis axes, independent of world yaw and quaternion sign."""
  w, x, y, z = np.moveaxis(quat, -1, 0)
  return np.stack(
    (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=-1
  )


@dataclass(frozen=True)
class FloorReference:
  targets: torch.Tensor
  actions: torch.Tensor
  joints: np.ndarray
  velocity: np.ndarray
  up: np.ndarray
  height: np.ndarray
  tilt_axes: np.ndarray

  @property
  def length(self):
    return len(self.actions)

  @classmethod
  def load(cls, demo: Path, robot: Q1Robot):
    verified = load_demonstration(demo, robot, "cpu")
    n = len(verified.phase_rows[0])
    with np.load(demo, allow_pickle=False) as archive:
      targets, q, v = (
        archive[k][: n + 1] for k in ("joint_target_rad", "qpos", "qvel")
      )
    if (
      q.shape != (n + 1, robot.model.nq)
      or v.shape != (n + 1, robot.model.nv)
      or targets.shape != (n + 1, robot.model.nu)
      or not all(np.isfinite(value).all() for value in (q, v, targets))
      or not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-4)
    ):
      raise ValueError(
        "Expected aligned finite floor poses, velocities and setpoints including the first micro frame"
      )
    # Compensate pelvis tilt via both possible ground supports. Shoulder and
    # ankle corrections are smaller than those at the hip. The yaw axes can
    # affect tilt when the pelvis is lying flat.
    axes = np.zeros((3, robot.model.nu))
    for side in ("left", "right"):
      for axis, name in enumerate(("roll", "pitch", "yaw")):
        for joint, scale in (("hip", 0.65), ("shoulder", 0.35), ("ankle", 0.25)):
          if joint == "ankle" and name == "yaw":
            continue
          idx = robot.joint_names.index(f"{side}_{joint}_{name}_joint")
          axes[axis, idx] = scale
    return cls(
      torch.tensor(targets, dtype=torch.float32),
      verified.actions[:n],
      q[:, 7:],
      v[:, 6:],
      _body_up(q[:, 3:7]),
      q[:, 2],
      axes,
    )


class FloorTracker:
  def __init__(self, params: FloorTrackingParams, reference: FloorReference):
    self.params = params
    self.reference = reference
    self.phase = 0.0
    self.steps = 0
    self.nominal_ticks = math.ceil(reference.length * params.start_fraction)

  def budget(self, settle_steps: int = 50):
    if settle_steps < 0:
      raise ValueError("Expected nonnegative settling time")
    minimum_rate = self.params.phase_rate * (1 - 0.50 * self.params.phase_lock)
    return (
      self.nominal_ticks
      + math.ceil((self.reference.length - self.nominal_ticks) / min(1.0, minimum_rate))
      + settle_steps
    )

  def _advance(self, q, up, weight):
    """Nudge the clock toward the locally matching body pose without jumping phases."""
    ref, p = self.reference, self.params
    rate = p.phase_rate
    if weight and p.phase_lock and self.phase < ref.length:
      mid = round(self.phase)
      indices = np.arange(max(0, mid - 4), min(ref.length, mid + 4) + 1)
      distance = (
        np.mean((ref.joints[indices] - q[7:]) ** 2, axis=1)
        + 0.6 * np.sum((ref.up[indices] - up) ** 2, axis=1)
        + (3 * (ref.height[indices] - q[2])) ** 2
        + (0.012 * (indices - self.phase)) ** 2
      )
      offset = indices[distance.argmin()] - self.phase
      rate *= 1 + p.phase_lock * np.clip(offset * 0.35, -0.5, 0.5)
    return min(ref.length, self.phase + 1 + weight * (rate - 1))

  @torch.inference_mode()
  def action(self, env, meter):
    p, ref = self.params, self.reference
    data = meter.live
    q = data.qpos
    up = _body_up(q[3:7])
    phase = self.phase
    # Leave the ballistic part intact and ramp both timing and feedback in over 120 ms.
    weight = min(1.0, max(0.0, (self.steps - self.nominal_ticks + 1) / 6.0))
    self.phase = self._advance(q, up, weight)
    self.steps += 1
    # Compare the current body to the pre-action pose, and command the next
    # applied setpoint. The entry of the micro phase supplies the final sample.
    i = min(int(phase), ref.length - 1)
    alpha = phase - i
    j = int(self.phase)
    target = ref.targets[j]
    if self.phase > j:
      target = target.lerp(ref.targets[j + 1], self.phase - j)
    if weight and (p.joint_gain or p.tilt_gain or p.velocity_gain):
      desired = (1 - alpha) * ref.joints[i] + alpha * ref.joints[i + 1]
      vel = (1 - alpha) * ref.velocity[i] + alpha * ref.velocity[i + 1]
      goal_up = (1 - alpha) * ref.up[i] + alpha * ref.up[i + 1]
      tilt_error = np.cross(up, goal_up)
      # Reference velocity scales with the actual clock speed; holding the
      # ending posture commands zero desired speed. Absolute offsets never
      # accumulate and are bounded separately from the simulator's slew limit.
      correction = (
        p.joint_gain * (desired - q[7:])
        + p.velocity_gain * (vel * (self.phase - phase) - data.qvel[6:])
        + p.tilt_gain * (tilt_error @ ref.tilt_axes)
      )
      target = target + target.new_tensor(weight * np.clip(correction, -0.22, 0.22))
    lower, upper = env.robot.joint_limits.unbind(-1)
    target = target.clamp(lower, upper)
    previous = current_target(env)
    latent = (
      ((target - previous) / TARGET_STEP_RAD).clamp(-0.9999999, 0.9999999).atanh()
    )
    if phase == int(phase) and self.phase == phase + 1:
      # Reuse the recorded latent if it realizes the requested applied target,
      # including saturated actions whose latent cannot be recovered by atanh.
      recorded = ref.actions[int(phase)]
      realized = (previous + TARGET_STEP_RAD * recorded.tanh()).clamp(lower, upper)
      latent = torch.where((realized - target).abs() <= 4e-7, recorded, latent)
    return latent[None]
