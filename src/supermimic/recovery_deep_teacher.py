"""Simulation teacher for standing from validated balanced deep support."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from supermimic.recovery_balance import nominal_upright_target
from supermimic.recovery_crouch import supported_crouch
from supermimic.recovery_env import TARGET_STEP_RAD, RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_teacher import RISE_STEPS
from supermimic.robot import normalize_quat, quat_apply, quat_inverse

INITIAL_HOLD_STEPS = 8
STAND_STEPS = 100
COMMAND_DIM = 28
DEFAULT_BANDS = (0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36)
# Rank within each band in the default generator, calibrated on adjacent transfers.
DEFAULT_ROUTE = (0, 1, 1, 1, 0, 1, 0, 0, 0, 0)


def _depth_band_indices(depth: Tensor) -> Tensor:
  bands, indices = torch.unique(depth, sorted=True, return_inverse=True)
  if len(bands) != len(DEFAULT_BANDS) or not torch.allclose(
    bands, depth.new_tensor(DEFAULT_BANDS)
  ):
    raise ValueError("Expected the ten .18–.36 m deep support bands")
  return indices


@dataclass(frozen=True)
class DeepSupportTeacher:
  starts: RecoveryStarts
  target: Tensor
  pitch: Tensor
  gain: Tensor
  depth: Tensor
  reference_joint_rad: Tensor
  start_depth: Tensor
  band_ids: Tensor
  source_rows: Tensor
  route: Tensor
  nominal_target: Tensor

  @classmethod
  def load(
    cls, path: Path, starts: RecoveryStarts, device: str
  ) -> "DeepSupportTeacher":
    with np.load(path, allow_pickle=False) as archive:
      keys = (
        "balance_target_rad",
        "balance_pitch_ref_rad",
        "balance_gain",
        "depth_band_m",
        "joint_target_rad",
      )
      missing = set(keys) - set(archive.files)
      if missing:
        raise ValueError(
          f"{path}: missing deep support teacher fields {sorted(missing)}"
        )
      target, pitch, gain, depth, applied = (
        torch.as_tensor(archive[key], dtype=torch.float32, device=device)
        for key in keys
      )
      joint_names = tuple(archive["robot_joint_names"].tolist())
    count = len(starts.states)
    if (
      starts.labels != ("low_support",)
      or target.shape != (count, 22)
      or applied.shape != (count, 22)
      or any(x.shape != (count,) for x in (pitch, gain, depth))
      or not all(torch.isfinite(x).all() for x in (target, pitch, gain, depth, applied))
      or (gain <= 0).any()
    ):
      raise ValueError(f"{path}: invalid deep support teacher metadata")
    if starts.joint_targets is None or not torch.equal(
      applied, starts.joint_targets.to(device)
    ):
      raise ValueError(
        f"{path}: recovery starts must preserve the archived joint targets"
      )
    band_ids = _depth_band_indices(depth)
    route = []
    for band, preferred in enumerate(DEFAULT_ROUTE):
      pool = (band_ids == band).nonzero(as_tuple=True)[0]
      route.append(pool[min(preferred, len(pool) - 1)])
    nominal = target.new_zeros(22)
    for side in ("left", "right"):
      for joint, angle in (
        ("hip_pitch", -0.10),
        ("knee", 0.20),
        ("ankle_pitch", -0.10),
        ("elbow", 0.15),
      ):
        nominal[joint_names.index(f"{side}_{joint}_joint")] = angle
    return cls(
      starts,
      target,
      pitch,
      gain,
      depth,
      starts.states[:, 7:29].to(device).clone(),
      depth,
      band_ids,
      torch.arange(count, device=device),
      torch.stack(route),
      nominal,
    )

  def for_starts(self, starts: RecoveryStarts) -> "DeepSupportTeacher":
    """Keep the training route and map new physical starts to training references."""
    states, device = starts.states, self.target.device
    count = states.shape[0] if states.ndim else 0
    if (
      states.ndim != 2
      or states.shape != (count, self.starts.states.shape[1])
      or not count
      or starts.labels != ("low_support",)
      or starts.class_ids.shape != (count,)
      or (starts.class_ids != 0).any()
      or not torch.isfinite(states).all()
      or starts.depth_bands_m is None
      or starts.depth_bands_m.shape != (count,)
    ):
      raise ValueError(
        "Frozen deep support route needs matching physical starts and depth labels"
      )
    initial_target = starts.joint_targets
    if initial_target is not None and (
      initial_target.shape != (count, 22) or not torch.isfinite(initial_target).all()
    ):
      raise ValueError("Invalid initial actuator target in frozen-route start bank")
    depths = starts.depth_bands_m.to(device)
    band_ids = _depth_band_indices(depths)
    allowed = torch.isclose(depths[:, None], self.depth[None])
    error = (
      (states[:, None, 7:29].to(device) - self.reference_joint_rad[None])
      .square()
      .mean(dim=-1)
    )
    rows = error.masked_fill(~allowed, float("inf")).argmin(dim=-1)
    return replace(
      self, starts=starts, start_depth=depths, band_ids=band_ids, source_rows=rows
    )


@dataclass(frozen=True)
class DeepSupportDemonstrations:
  observations: Tensor
  commands: Tensor
  actions: Tensor
  applied_actions: Tensor
  reference_targets: Tensor
  qpos: Tensor
  applied_targets: Tensor
  initial_indices: Tensor
  initial_depth_m: Tensor
  frame_counts: Tensor
  reached_shallow: Tensor
  standing_steps: Tensor
  nonfoot_contact_steps: Tensor
  bilateral_drop_steps: Tensor
  passed: Tensor
  joint_names: tuple[str, ...]
  controller: str

  def summary(self) -> dict:
    passing_steps = self.standing_steps[self.passed]
    bands = {}
    for band in torch.unique(self.initial_depth_m).tolist():
      match = (self.initial_depth_m - band).abs() < 1e-5
      bands[f"{band:.2f}"] = {
        "starts": int(match.sum()),
        "passed": int((self.passed & match).sum()),
      }
    return {
      "controller": self.controller,
      "starts": len(self.initial_indices),
      "passed": int(self.passed.sum()),
      "shallow_handoffs": int(self.reached_shallow.sum()),
      "min_passed_stand_seconds": int(passing_steps.min()) / 50
      if passing_steps.numel()
      else None,
      "samples": len(self.observations),
      "per_depth_band_m": bands,
    }


def _validate_steps(phase_steps: int, final_steps: int) -> None:
  if phase_steps < RISE_STEPS or final_steps < RISE_STEPS + STAND_STEPS:
    raise ValueError(
      "Deep support phases need interpolation and a final two-second hold"
    )


def _phase_command(
  teacher: DeepSupportTeacher, indices: Tensor, tick: int, phase_steps: int
) -> tuple[Tensor, Tensor, Tensor]:
  band = teacher.band_ids[indices]
  last_band = len(teacher.route) - 1
  handoff = INITIAL_HOLD_STEPS + (last_band - band) * phase_steps
  phase_tick = max(tick - INITIAL_HOLD_STEPS, 0)
  phase = phase_tick // phase_steps
  upright = tick >= handoff
  source_band = (band + phase).clamp_max(last_band)
  source = teacher.route[source_band]
  source = torch.where((source_band == band), teacher.source_rows[indices], source)
  dest = teacher.route[(source_band + 1).clamp_max(last_band)]
  timing = torch.where(
    upright, tick - handoff, torch.full_like(handoff, phase_tick % phase_steps)
  )
  ratio = (timing / RISE_STEPS).clamp(0, 1)
  progress = ratio.square() * (3 - 2 * ratio)
  depths = torch.where(upright, 0.419, teacher.depth[dest])
  description = torch.stack(
    (teacher.depth[source], depths, progress, upright.to(progress.dtype)), dim=-1
  )
  q_goal = torch.where(upright[:, None], teacher.nominal_target, teacher.target[dest])
  pitch_goal = torch.where(upright, 0.0, teacher.pitch[dest])
  gain_goal = torch.where(upright, 1.6, teacher.gain[dest])
  command = torch.cat(
    (
      description,
      torch.lerp(teacher.target[source], q_goal, progress[:, None]),
      torch.lerp(teacher.pitch[source], pitch_goal, progress)[:, None],
      torch.lerp(teacher.gain[source], gain_goal, progress)[:, None],
    ),
    dim=-1,
  )
  return upright, handoff, command


def deep_support_command(
  teacher: DeepSupportTeacher,
  indices: Tensor,
  tick: int,
  *,
  phase_steps: int = 120,
  final_steps: int = 265,
) -> Tensor:
  """Return phase fields, 22 reference angles, pitch reference and balance gain."""
  _validate_steps(phase_steps, final_steps)
  if tick < 0:
    raise ValueError("Deep support command ticks must be nonnegative")
  return _phase_command(teacher, indices, tick, phase_steps)[-1]


@torch.no_grad()
def deep_support_demonstrations(
  env: RecoveryEnv,
  teacher: DeepSupportTeacher,
  initial_indices: Tensor | None = None,
  *,
  phase_steps: int = 120,
  final_steps: int = 265,
  policy: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None,
  collect_frames: bool = True,
) -> DeepSupportDemonstrations:
  """Run the teacher or a learned policy without intermediate resets or fallback."""
  _validate_steps(phase_steps, final_steps)
  if not torch.equal(env.start_states, teacher.starts.states.to(env.device)):
    raise ValueError(
      "Deep support teacher and environment must use the same start bank"
    )
  if not torch.equal(teacher.nominal_target, nominal_upright_target(env)):
    raise ValueError("Deep support teacher expects the Q1 V3 standing joint target")
  if initial_indices is None:
    initial_indices = torch.arange(len(env.start_states), device=env.device)
  else:
    initial_indices = initial_indices.to(env.device)
  if (
    initial_indices.ndim != 1
    or initial_indices.dtype != torch.long
    or not initial_indices.numel()
    or (initial_indices < 0).any()
    or (initial_indices >= len(env.start_states)).any()
  ):
    raise ValueError("Deep support starts must be a nonempty vector of valid indices")

  selected_bands = teacher.band_ids[initial_indices]
  last_band = len(teacher.route) - 1
  handoff_steps = INITIAL_HOLD_STEPS + (last_band - selected_bands) * phase_steps
  lengths = handoff_steps + final_steps
  total_ticks = int(lengths.max())
  count = len(initial_indices)
  device = env.device
  stored_ticks = total_ticks if collect_frames else 0
  observations = env.start_states.new_zeros((stored_ticks, count, env.actor_obs_dim))
  commands = env.start_states.new_zeros((stored_ticks, count, COMMAND_DIM))
  actions = env.start_states.new_zeros((stored_ticks, count, env.action_dim))
  applied = torch.zeros_like(actions)
  reference = env.start_states.new_zeros(
    (stored_ticks if policy is None else 0, count, env.action_dim)
  )
  qpos = env.start_states.new_zeros((stored_ticks + int(collect_frames), count, 29))
  standing = torch.zeros(count, dtype=torch.long, device=device)
  nonfoot = torch.zeros_like(standing)
  feet_drop = torch.zeros_like(standing)
  handoff_passed = torch.zeros(count, dtype=torch.bool, device=device)
  env_ids = torch.arange(env.num_envs, device=device)
  robot, simulator = env.robot, env.simulator
  ankles = {
    axis: [
      robot.joint_names.index(f"{side}_ankle_{axis}_joint")
      for side in ("left", "right")
    ]
    for axis in ("pitch", "roll")
  }
  knees = [
    7 + robot.joint_names.index(f"{side}_knee_joint") for side in ("left", "right")
  ]
  low, high = robot.joint_limits.T

  for first in range(0, count, env.num_envs):
    stop = min(first + env.num_envs, count)
    cols = slice(first, stop)
    valid = stop - first
    actual = slice(0, valid)
    padded = first + env_ids.clamp_max(valid - 1)
    start_indices = initial_indices[padded]
    cutoff = lengths[padded]
    obs, _ = env.reset(env_ids, start_indices)
    if collect_frames:
      qpos[0, cols] = simulator.qpos[actual]
    zero = robot.default_q + simulator.context[:, robot.context_layout.motor_offset]
    local_handoff = torch.zeros_like(env_ids, dtype=torch.bool)
    high_run = torch.zeros_like(env_ids)
    best_run = torch.zeros_like(env_ids)
    other_contact = torch.zeros_like(env_ids)
    foot_missing = torch.zeros_like(env_ids)
    batch_ticks = int(cutoff.max())

    for tick in range(batch_ticks):
      before = simulator.state()
      upright, handoffs, command = _phase_command(
        teacher, start_indices, tick, phase_steps
      )
      if tick >= INITIAL_HOLD_STEPS and (tick - INITIAL_HOLD_STEPS) % phase_steps == 0:
        local_handoff |= (handoffs == tick) & supported_crouch(env, before)
      previous = zero + simulator.action_scale * simulator.last_action
      if policy is None:
        q_target = command[:, 4:26].clone()
        ref_pitch, gain = command[:, 26], command[:, 27]
        inverse = quat_inverse(normalize_quat(before[:, 3:7]))
        gravity = quat_apply(inverse, robot.gravity_direction)
        gyro = quat_apply(inverse, before[:, 32:35])
        for axis, error, speed in (
          ("pitch", torch.atan2(gravity[:, 0], -gravity[:, 2]) - ref_pitch, gyro[:, 1]),
          ("roll", torch.atan2(-gravity[:, 1], -gravity[:, 2]), gyro[:, 0]),
        ):
          q_target[:, ankles[axis]] += (gain * error + 0.05 * speed).clamp(-0.25, 0.25)[
            :, None
          ]
        q_target.clamp_(low, high)
        if collect_frames:
          reference[tick, cols] = q_target[actual]
        action = ((q_target - previous) / TARGET_STEP_RAD).clamp(-0.99, 0.99).atanh()
      else:
        action = policy(obs, command, previous)
      active = tick < cutoff
      if collect_frames:
        observations[tick, cols] = obs[actual]
        commands[tick, cols] = command[actual]
        actions[tick, cols] = action[actual]
      obs, _, _, _, _ = env.step(action)
      after = simulator.state()
      if collect_frames:
        applied[tick, cols] = (zero + simulator.action_scale * simulator.last_action)[
          actual
        ]
        qpos[tick + 1, cols] = torch.where(
          active[actual, None], after[actual, :29], qpos[tick, cols]
        )
      contacts = env.support_contacts
      other_contact += contacts[:, 2] & active
      foot_missing += active & ~contacts[:, :2].all(dim=-1)
      stable_standing = (
        (env.stand_count > 0)
        & (after[:, 2] > 0.40)
        & (after[:, knees] < 0.60).all(dim=-1)
        & upright
        & active
      )
      high_run = torch.where(stable_standing, high_run + 1, 0)
      best_run = torch.maximum(best_run, high_run)

    if collect_frames:
      qpos[batch_ticks + 1 :, cols] = qpos[batch_ticks, cols]
    standing[cols] = best_run[actual]
    nonfoot[cols] = other_contact[actual]
    feet_drop[cols] = foot_missing[actual]
    handoff_passed[cols] = local_handoff[actual]

  passed = (
    handoff_passed & (standing >= STAND_STEPS) & (nonfoot == 0) & (feet_drop == 0)
  )
  samples = passed[None] & (
    torch.arange(stored_ticks, device=device)[:, None] < lengths
  )
  return DeepSupportDemonstrations(
    observations[samples],
    commands[samples],
    actions[samples],
    applied[samples],
    reference[samples] if policy is None else reference.flatten(end_dim=1),
    qpos,
    applied,
    initial_indices,
    teacher.start_depth[initial_indices],
    lengths + 1,
    handoff_passed,
    standing,
    nonfoot,
    feet_drop,
    passed,
    robot.joint_names,
    "deep_support_simulation_teacher"
    if policy is None
    else "deep_support_learned_policy",
  )


def export_deep_support_demonstrations(
  path: Path, result: DeepSupportDemonstrations
) -> None:
  """Write trajectories and accepted expert samples with explicit frame counts."""
  metadata = {
    key: value.detach().cpu().numpy()
    for key, value in vars(result).items()
    if isinstance(value, Tensor)
  }
  with path.open("xb") as file:
    np.savez_compressed(
      file,
      **metadata,
      robot_joint_names=np.asarray(result.joint_names),
      robot_name="q1_v3",
      controller=result.controller,
      root_quat_order="wxyz",
      fps=50.0,
    )
