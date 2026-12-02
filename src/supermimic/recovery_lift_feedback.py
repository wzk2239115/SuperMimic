"""Bounded sagittal, lateral and height feedback for simulated Q1 micro-lifts."""

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import Tensor

from supermimic.recovery_bridge_eval import Support, SupportMeter
from supermimic.recovery_env import TARGET_STEP_RAD
from supermimic.recovery_lift_tracking import LiftReference
from supermimic.recovery_micro_eval import current_target
from supermimic.robot import Q1Robot

FEEDBACK_VARIANT = "lift_feedback"
PARAMETER_BOUNDS = {
  "phase_rate": (0.35, 1.0),
  "pitch_gain": (0.0, 1.6),
  "roll_gain": (0.0, 1.4),
  "load_gain": (-0.20, 0.20),
  "height_gain": (0.0, 5.0),
}


@dataclass(frozen=True)
class FeedbackParams:
  """Rate in reference frames/tick, angle gains in rad/rad, load in rad, height in rad/m."""

  phase_rate: float = 0.65
  pitch_gain: float = 0.0
  roll_gain: float = 0.0
  load_gain: float = 0.0
  height_gain: float = 0.0

  def __post_init__(self):
    for name, (lo, hi) in PARAMETER_BOUNDS.items():
      if not lo <= getattr(self, name) <= hi:
        raise ValueError(f"{name} must be finite and in [{lo}, {hi}]")


def _posture(data: mujoco.MjData, torso: int) -> np.ndarray:
  # World up in torso axes; these errors are invariant to the initial floor yaw.
  x, y, z = data.xmat[torso, 6:9]
  return np.array((math.atan2(-x, z), math.atan2(y, z), data.qpos[2]))


@dataclass(frozen=True)
class FeedbackReference:
  targets: Tensor
  posture: np.ndarray
  joints: np.ndarray  # [hip pitch, hip roll, knee, ankle pitch, ankle roll] x [L, R]

  @classmethod
  def load(cls, demo: Path, robot: Q1Robot) -> "FeedbackReference":
    recorded = LiftReference.load(demo, robot)
    with np.load(demo, allow_pickle=False) as archive:
      rows = np.flatnonzero(archive["phase_ids"] == 1)
      qpos = archive["qpos"][rows[0] : rows[-1] + 2]
    if (
      qpos.shape != (len(recorded.targets), robot.model.nq)
      or not np.isfinite(qpos).all()
    ):
      raise ValueError(
        "Expected a finite pre-action pose per micro frame and its endpoint"
      )
    data = mujoco.MjData(robot.model)
    posture = []
    for q in qpos:
      data.qpos[:] = q
      mujoco.mj_kinematics(robot.model, data)
      posture.append(_posture(data, robot.torso_id))
    joints = [
      [robot.joint_names.index(f"{side}_{joint}_joint") for side in ("left", "right")]
      for joint in ("hip_pitch", "hip_roll", "knee", "ankle_pitch", "ankle_roll")
    ]
    return cls(recorded.targets, np.stack(posture), np.asarray(joints))


class FeedbackTracker:
  """Read only the last measured physical state and command the next 50 Hz tick."""

  def __init__(self, params: FeedbackParams, reference: FeedbackReference):
    self.params = params
    self.reference = reference
    self.tick = 0
    self.previous_error = None
    self.rate_error = np.zeros(3)
    self.load_difference = 0.0

  @torch.inference_mode()
  def action(self, env, meter: SupportMeter, support: Support) -> Tensor:
    ref, params = self.reference, self.params
    end = len(ref.targets) - 1
    phase = min(self.tick * params.phase_rate, end)
    i = min(int(phase), end - 1)
    goal = ref.posture[i] + (phase - i) * (ref.posture[i + 1] - ref.posture[i])
    measured = _posture(meter.scratch, meter.torso)
    # A crouched torso can lean substantially at entry. Once the pelvis approaches
    # lift height, blend toward a trunk orientation inside the upright criterion.
    tilt = np.linalg.norm(goal[:2])
    fraction = np.clip((measured[2] - 0.25) / 0.05, 0.0, 1.0)
    if tilt > 0.40:
      goal[:2] *= 1.0 - fraction * (1.0 - 0.40 / tilt)
    error = measured - goal
    if self.previous_error is not None:
      self.rate_error += 0.35 * ((error - self.previous_error) * 50 - self.rate_error)
    self.previous_error = error
    # Lead errors by 70 ms to damp a rapid overshoot. Limit the differentiated
    # term's effect when a new foot contact creates a transient.
    lead = error + 0.07 * np.clip(
      self.rate_error, [-1.5, -1.5, -0.40], [1.5, 1.5, 0.40]
    )
    left, right = support.foot_load_bw
    imbalance = (left - right) / max(left + right, 0.20)
    self.load_difference += 0.30 * (imbalance - self.load_difference)
    pitch = np.clip(params.pitch_gain * lead[0], -0.20, 0.20)
    roll = np.clip(params.roll_gain * lead[1], -0.16, 0.16)
    flex = np.clip(params.height_gain * lead[2], -0.20, 0.20)
    balance = np.clip(params.load_gain * self.load_difference, -0.15, 0.15)
    # A positive flexion lowers the pelvis. For positive load gain the heavier
    # leg flexes and the lighter leg extends, keeping the average length.
    knee = np.clip([flex + balance, flex - balance], -0.22, 0.22)
    corrections = np.stack(
      (
        0.45 * pitch - 0.5 * knee,
        np.full(2, 0.35 * roll),
        knee,
        np.clip(pitch - 0.5 * knee, -0.22, 0.22),
        np.full(2, roll),
      )
    )

    self.tick += 1
    phase = min(self.tick * params.phase_rate, end)
    i = min(int(phase), end - 1)
    target = ref.targets[i].lerp(ref.targets[i + 1], phase - i)
    # Corrections are absolute offsets to the current reference target. They
    # ramp in over 120 ms and never accumulate into the next setpoint.
    ramp = min(self.tick / 6, 1.0)
    target[ref.joints] += target.new_tensor(corrections * ramp)
    lower, upper = env.robot.joint_limits.unbind(-1)
    movement = (target.clamp(lower, upper) - current_target(env)) / TARGET_STEP_RAD
    return movement.clamp(-0.9999999, 0.9999999).atanh()[None]
