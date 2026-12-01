"""Independently replay Q1 search prefixes and validate a continuous stand-up."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro
from torch import Tensor

from supermimic.recovery_crouch import supported_crouch
from supermimic.recovery_deep_distill import digest, load_deep_support_policy
from supermimic.recovery_deep_teacher import (
  INITIAL_HOLD_STEPS,
  STAND_STEPS,
  DeepSupportTeacher,
  deep_support_command,
)
from supermimic.recovery_env import RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot


@dataclass
class Config:
  robot_xml: Path
  starts: Path
  candidates: tuple[Path, ...]
  deep_starts: Path
  deep_checkpoint: Path
  output: Path
  max_candidates: int = 24
  cpu_threads: int = 2
  basin_steps: int = 10
  capture_margin_m: float = 0.005
  trace_dir: Path | None = None
  try_early_handoff: bool = False
  early_handoff_trials: int = 5


@dataclass(frozen=True)
class Candidate:
  source: Path
  row: int
  start_index: int
  search_start_index: int | None
  actions: Tensor
  score: float | None


def load_candidates(
  paths: tuple[Path, ...], starts: RecoveryStarts, robot: Q1Robot
) -> list[Candidate]:
  selected: list[Candidate] = []
  for path in paths:
    with np.load(path, allow_pickle=False) as archive:
      if str(archive["asset_sha256"].item()) != robot.asset_sha256:
        raise ValueError(
          f"{path}: candidate assets do not match the Q1 simulation model"
        )
      if float(archive["fps"].item()) != 50.0:
        raise ValueError(f"{path}: candidate actions must run at 50 Hz")
      actions = np.asarray(archive["actions"], dtype=np.float32)
      if actions.ndim != 3:
        raise ValueError(f"{path}: expected [candidate, step, joint] actions")
      count, steps, joints = actions.shape
      if count < 1 or steps < 1 or joints != robot.model.nu:
        raise ValueError(f"{path}: expected nonempty Q1 latent action prefixes")
      indices = archive["start_indices"]
      lengths = archive["lengths"] if "lengths" in archive else np.full(count, steps)
      scores = archive["score"] if "score" in archive else None
      search_indices = (
        archive["search_start_indices"] if "search_start_indices" in archive else None
      )
      for name, array in (
        ("start_indices", indices),
        ("lengths", lengths),
        ("search_start_indices", search_indices),
      ):
        if array is not None and (
          array.shape != (count,) or not np.issubdtype(array.dtype, np.integer)
        ):
          raise ValueError(f"{path}: expected an integer vector for {name}")
      if scores is not None and (
        scores.shape != (count,) or not np.isfinite(scores).all()
      ):
        raise ValueError(f"{path}: invalid candidate scores")
      if np.any(indices < 0) or np.any(indices >= len(starts.states)):
        raise ValueError(
          f"{path}: candidate start indices are outside the physical bank"
        )
      if search_indices is not None and (
        np.any(search_indices < 0) or np.any(search_indices >= len(starts.states))
      ):
        raise ValueError(f"{path}: search start indices are outside the physical bank")
      if np.any(lengths < 1) or np.any(lengths > steps):
        raise ValueError(f"{path}: invalid candidate prefix lengths")
    for row, (index, length) in enumerate(zip(indices, lengths, strict=True)):
      prefix = actions[row, :length].copy()
      if not np.isfinite(prefix).all():
        raise ValueError(f"{path}:{row}: nonfinite action in replayed prefix")
      selected.append(
        Candidate(
          path,
          row,
          int(index),
          int(search_indices[row]) if search_indices is not None else None,
          torch.from_numpy(prefix),
          float(scores[row]) if scores is not None else None,
        )
      )
  if not selected:
    raise ValueError("Supply at least one Q1 candidate")
  return sorted(
    selected,
    key=lambda item: item.score if item.score is not None else -float("inf"),
    reverse=True,
  )


def diverse_candidates(candidates: list[Candidate], limit: int) -> list[Candidate]:
  """Take the highest-ranked prefix of each physical start before repeats."""
  first: dict[int, Candidate] = {}
  repeats: list[Candidate] = []
  for candidate in candidates:
    if candidate.start_index in first:
      repeats.append(candidate)
    else:
      first[candidate.start_index] = candidate
  return [*first.values(), *repeats][:limit]


def support_margin(points: np.ndarray, point: np.ndarray) -> float | None:
  """Signed distance to the boundary of the positively loaded contact hull."""
  vertices = sorted(set(map(tuple, points.tolist())))
  if len(vertices) < 3:
    return None

  def half(sequence):
    result: list[tuple[float, float]] = []
    for current in sequence:
      while len(result) >= 2:
        a, b = result[-2:]
        turn = (b[0] - a[0]) * (current[1] - a[1]) - (b[1] - a[1]) * (current[0] - a[0])
        if turn > 1e-12:
          break
        result.pop()
      result.append(current)
    return result

  hull = np.asarray(half(vertices)[:-1] + half(reversed(vertices))[:-1])
  if len(hull) < 3:
    return None
  edges = np.roll(hull, -1, axis=0) - hull
  offset = point[None] - hull
  separation = (
    edges[:, 0] * offset[:, 1] - edges[:, 1] * offset[:, 0]
  ) / np.linalg.norm(edges, axis=1)
  return float(separation.min())


@dataclass(frozen=True)
class Support:
  height_m: float
  foot_load_bw: tuple[float, float]
  other_contacts: tuple[str, ...]
  com_margin_m: float | None
  capture_margin_m: float | None
  root_speed_m_s: float
  root_spin_rad_s: float
  joint_speed_rad_s: float
  torso_up_cos: float

  @property
  def loaded(self) -> bool:
    return min(self.foot_load_bw) >= 0.08 and sum(self.foot_load_bw) >= 0.60

  def in_basin(self, margin_m: float) -> bool:
    return (
      self.loaded
      and not self.other_contacts
      and not any(self.basin_failures(margin_m).values())
    )

  def basin_failures(self, margin_m: float) -> dict[str, bool]:
    """Posture and motion checks after both feet have taken the load."""
    return {
      "capture_margin": self.capture_margin_m is None
      or not self.capture_margin_m >= margin_m,
      "height_band": not 0.15 <= self.height_m <= 0.37,
      "torso_upright": not self.torso_up_cos >= 0.60,
      "root_linear_speed": not self.root_speed_m_s <= 0.18,
      "root_angular_speed": not self.root_spin_rad_s <= 0.40,
      "joint_speed": not self.joint_speed_rad_s <= 0.80,
    }


class SupportMeter:
  def __init__(self, env: RecoveryEnv, world: int = 0) -> None:
    self.model = env.simulator.cpu_models[world]
    self.live = env.simulator.cpu_data[world]
    self.scratch = mujoco.MjData(self.model)
    self.foot_bodies = [
      self.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")
    ]
    self.root = env.robot.root_id
    self.torso = env.robot.torso_id
    self.gravity = abs(float(self.model.opt.gravity[2]))
    self.weight = self.gravity * float(self.model.body_subtreemass[self.root])
    if self.weight <= 0:
      raise ValueError("Support measurements require positive gravity and mass")

  def read(self) -> Support:
    model, data = self.model, self.scratch
    # Re-evaluate the actual integrated state on scratch data. Re-running
    # contact dynamics on the live world would change its warm start.
    data.qpos[:] = self.live.qpos
    data.qvel[:] = self.live.qvel
    data.ctrl[:] = self.live.ctrl
    data.qacc_warmstart[:] = self.live.qacc_warmstart
    mujoco.mj_forward(model, data)
    mujoco.mj_subtreeVel(model, data)
    vertical = [0.0, 0.0]
    nonfoot: set[str] = set()
    points = []
    wrench = np.zeros(6)
    for i in range(data.ncon):
      contact = data.contact[i]
      if contact.efc_address < 0:
        continue
      first, second = model.geom_bodyid[contact.geom]
      if min(first, second) != 0:
        continue
      body = int(max(first, second))
      if body not in self.foot_bodies:
        nonfoot.add(model.body(body).name)
        continue
      mujoco.mj_contactForce(model, data, i, wrench)
      force_z = abs(float(wrench[:3] @ contact.frame.reshape(3, 3)[:, 2]))
      vertical[self.foot_bodies.index(body)] += force_z / self.weight
      if force_z > 0.001 * self.weight:
        points.append(contact.pos[:2].copy())
    hull = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    com = data.subtree_com[self.root]
    capture = com[:2] + data.subtree_linvel[self.root, :2] * np.sqrt(
      max(0.01, com[2]) / self.gravity
    )
    return Support(
      float(data.qpos[2]),
      (vertical[0], vertical[1]),
      tuple(sorted(nonfoot)),
      support_margin(hull, com[:2]),
      support_margin(hull, capture),
      float(np.linalg.norm(data.qvel[:3])),
      float(np.linalg.norm(data.qvel[3:6])),
      float(np.abs(data.qvel[6:]).max()),
      float(data.xmat[self.torso, 8]),
    )


def replay(
  env: RecoveryEnv,
  meter: SupportMeter,
  teacher: DeepSupportTeacher,
  policy,
  candidate: Candidate,
  cfg: Config,
) -> tuple[dict, list[np.ndarray], list[np.ndarray]]:
  ids = torch.zeros(1, dtype=torch.long)
  obs, _ = env.reset(ids, torch.tensor([candidate.start_index]))
  qpos = [meter.live.qpos.copy()]
  contacts = [env._active_contacts()[0].numpy().copy()]
  trailing = longest = 0
  eligible_steps: list[int] = []
  eligible_dynamics: dict[int, tuple[np.ndarray, Tensor]] = {}
  best_loaded_capture = None
  terminal = meter.read()
  for step, action in enumerate(candidate.actions, start=1):
    obs, _, _, _, _ = env.step(action[None])
    terminal = meter.read()
    margin = terminal.capture_margin_m
    if terminal.loaded and not terminal.other_contacts and margin is not None:
      best_loaded_capture = (
        margin if best_loaded_capture is None else max(best_loaded_capture, margin)
      )
    trailing = trailing + 1 if terminal.in_basin(cfg.capture_margin_m) else 0
    longest = max(longest, trailing)
    if trailing >= cfg.basin_steps:
      eligible_steps.append(step)
      if cfg.try_early_handoff:
        eligible_dynamics[step] = (
          meter.live.qvel.copy(),
          env.simulator.last_action.clone(),
        )
    qpos.append(meter.live.qpos.copy())
    contacts.append(env.support_contacts[0].numpy().copy())
  prefix_steps = len(candidate.actions)
  if cfg.try_early_handoff:
    count = min(cfg.early_handoff_trials, len(eligible_steps))
    proposed_steps = [
      eligible_steps[i * (len(eligible_steps) - 1) // max(1, count - 1)]
      for i in range(count)
    ]
  else:
    proposed_steps = [prefix_steps] if trailing >= cfg.basin_steps else []
  trials = []
  result = {
    "candidate": str(candidate.source),
    "candidate_row": candidate.row,
    "start_index": candidate.start_index,
    "search_start_index": candidate.search_start_index,
    "score": candidate.score,
    "prefix_steps": prefix_steps,
    "terminal": vars(terminal),
    "best_loaded_capture_margin_m": best_loaded_capture,
    "longest_basin_steps": longest,
    "terminal_basin_steps": trailing,
    "first_eligible_handoff_step": eligible_steps[0] if eligible_steps else None,
    "tested_handoff_steps": [],
    "handoff_trials": trials,
    "handoff_step": None,
    "basin_passed": bool(proposed_steps),
    "stand_passed": False,
  }
  best = None
  best_trace = qpos, contacts
  for step in proposed_steps:
    if cfg.try_early_handoff:
      obs, _ = env.reset(ids, torch.tensor([candidate.start_index]))
      for action in candidate.actions[:step]:
        obs, _, _, _, _ = env.step(action[None])
      qvel, last_action = eligible_dynamics[step]
      if not (
        np.array_equal(meter.live.qpos, qpos[step])
        and np.array_equal(meter.live.qvel, qvel)
        and torch.equal(env.simulator.last_action, last_action)
      ):
        raise RuntimeError("CPU handoff replay did not reproduce the open-loop state")
    trial_qpos = qpos[: step + 1]
    trial_contacts = contacts[: step + 1]
    trial = {
      "handoff_step": step,
      "handoff_support": vars(meter.read()),
      **replay_bridge(env, meter, teacher, policy, obs, trial_qpos, trial_contacts),
    }
    result["tested_handoff_steps"].append(step)
    trials.append(trial)
    if best is None or (
      trial["stand_passed"],
      trial["consecutive_standing_steps"],
      trial["bridge_steps"],
    ) > (
      best["stand_passed"],
      best["consecutive_standing_steps"],
      best["bridge_steps"],
    ):
      best = trial
      best_trace = trial_qpos, trial_contacts
    if trial["stand_passed"]:
      break
  if best is not None:
    result.update(best)
  return result, *best_trace


def deep_bridge_anchor(
  env: RecoveryEnv, teacher: DeepSupportTeacher
) -> tuple[Tensor, int]:
  """Select the training reference nearest to the actual state at handoff."""
  state = env.simulator.state()[0]
  references = teacher.starts.states
  joint_error = (references[:, 7:29] - state[7:29]).square().mean(dim=-1)
  height_error = (references[:, 2] - state[2]).square()
  anchor = (joint_error + 25 * height_error).argmin().view(1)
  phase_steps = 120
  handoff = (
    INITIAL_HOLD_STEPS
    + (len(teacher.route) - 1 - int(teacher.band_ids[anchor])) * phase_steps
  )
  return anchor, handoff


def replay_bridge(
  env: RecoveryEnv,
  meter: SupportMeter,
  teacher: DeepSupportTeacher,
  policy,
  obs: Tensor,
  qpos: list[np.ndarray],
  contacts: list[np.ndarray],
  record_action: Callable[[Tensor, Tensor], None] | None = None,
) -> dict:
  # Select a nearby fixed training reference from the actual physical state.
  # The sensor observation and actual actuator demand carry through unchanged.
  initial_frames = len(qpos)
  anchor, handoff = deep_bridge_anchor(env, teacher)
  final_steps = 265
  knees = [
    7 + env.robot.joint_names.index(f"{side}_knee_joint") for side in ("left", "right")
  ]
  shallow_passed = False
  high_run = best_high_run = 0
  status = "no_two_second_stand"
  zero = (
    env.robot.default_q
    + env.simulator.context[:, env.robot.context_layout.motor_offset]
  )
  for tick in range(handoff + final_steps):
    if tick == handoff:
      shallow_passed = bool(supported_crouch(env, env.simulator.state())[0])
      if not shallow_passed:
        status = "missed_shallow_guard"
        break
    command = deep_support_command(teacher, anchor, tick)
    previous = zero + env.simulator.action_scale * env.simulator.last_action
    action = policy(obs, command, previous)
    if record_action is not None:
      record_action(obs, action)
    obs, _, _, _, _ = env.step(action)
    state = env.simulator.state()[0]
    flags = env.support_contacts[0]
    qpos.append(meter.live.qpos.copy())
    contacts.append(flags.numpy().copy())
    if not bool(flags[:2].all()) or bool(flags[2]):
      status = "lost_bilateral_only_contact"
      break
    high = (
      shallow_passed
      and state[2] > 0.40
      and bool((state[knees] < 0.60).all())
      and int(env.stand_count[0]) > 0
    )
    if high:
      support = meter.read()
      high = support.loaded and not support.other_contacts
    high_run = high_run + 1 if high else 0
    best_high_run = max(best_high_run, high_run)
    if high_run >= STAND_STEPS:
      status = "passed"
      break
  return {
    "bridge_status": status,
    "stand_passed": status == "passed",
    "bridge_reference_row": int(anchor[0]),
    "bridge_reference_depth_m": float(teacher.depth[anchor[0]]),
    "bridge_steps": len(qpos) - initial_frames,
    "shallow_passed": shallow_passed,
    "consecutive_standing_steps": best_high_run,
    "final_support": vars(meter.read()),
  }


def run(cfg: Config) -> None:
  if (
    min(cfg.cpu_threads, cfg.max_candidates, cfg.basin_steps, cfg.early_handoff_trials)
    < 1
  ):
    raise ValueError(
      "CPU threads, candidate limit, basin dwell and trials must be positive"
    )
  if not np.isfinite(cfg.capture_margin_m) or cfg.capture_margin_m < 0:
    raise ValueError("Capture margin must be finite and nonnegative")
  if cfg.output.exists():
    raise FileExistsError(cfg.output)
  torch.set_num_threads(cfg.cpu_threads)
  robot = Q1Robot(cfg.robot_xml).to("cpu")
  starts = RecoveryStarts.load(cfg.starts, robot, "cpu")
  candidates = diverse_candidates(
    load_candidates(cfg.candidates, starts, robot), cfg.max_candidates
  )
  deep = RecoveryStarts.load(cfg.deep_starts, robot, "cpu")
  teacher = DeepSupportTeacher.load(cfg.deep_starts, deep, "cpu")
  checkpoint = torch.load(cfg.deep_checkpoint, map_location="cpu", weights_only=True)
  if checkpoint.get("reference_bank_sha256") != digest(cfg.deep_starts):
    raise ValueError(
      "Deep checkpoint requires its exact frozen training reference bank"
    )
  env = RecoveryEnv(
    robot,
    starts,
    1,
    "cpu",
    episode_steps=max(len(c.actions) for c in candidates) + 1500,
  )
  meter = SupportMeter(env)
  policy = load_deep_support_policy(env, cfg.deep_checkpoint)
  if cfg.trace_dir is not None:
    cfg.trace_dir.mkdir(parents=True, exist_ok=False)
  evaluated = []
  for index, candidate in enumerate(candidates):
    result, qpos, contacts = replay(env, meter, teacher, policy, candidate, cfg)
    result["start_class"] = starts.labels[int(starts.class_ids[candidate.start_index])]
    result["start_height_m"] = float(starts.states[candidate.start_index, 2])
    if candidate.search_start_index is not None:
      result["search_pose_class"] = starts.labels[
        int(starts.class_ids[candidate.search_start_index])
      ]
    evaluated.append(result)
    if cfg.trace_dir is not None:
      trace = cfg.trace_dir / f"candidate_{index:03d}.npz"
      np.savez_compressed(
        trace,
        qpos=np.asarray(qpos, dtype=np.float32),
        floor_contacts=np.asarray(contacts),
        fps=50.0,
        robot_name="q1_v3",
        root_quat_order="wxyz",
        robot_joint_names=np.asarray(robot.joint_names),
        prefix_steps=result["handoff_step"] or len(candidate.actions),
        original_prefix_steps=len(candidate.actions),
        controller="cpu_continuous_bridge",
      )
      result["trace"] = str(trace)
    print(json.dumps(result, allow_nan=False), flush=True)
  report = {
    "candidates": len(evaluated),
    "basin_passed": sum(int(row["basin_passed"]) for row in evaluated),
    "stand_passed": sum(int(row["stand_passed"]) for row in evaluated),
    "required_basin_steps": cfg.basin_steps,
    "required_capture_margin_m": cfg.capture_margin_m,
    "try_early_handoff": cfg.try_early_handoff,
    "early_handoff_trials": cfg.early_handoff_trials,
    "rows": evaluated,
  }
  per_pose_class = {}
  for label in sorted({row["start_class"] for row in evaluated}):
    rows = [row for row in evaluated if row["start_class"] == label]
    per_pose_class[label] = {
      "candidates": len(rows),
      "basin_passed": sum(int(row["basin_passed"]) for row in rows),
      "stand_passed": sum(int(row["stand_passed"]) for row in rows),
      "distinct_starts": len({row["start_index"] for row in rows}),
      "distinct_starts_basin_passed": len(
        {row["start_index"] for row in rows if row["basin_passed"]}
      ),
      "distinct_starts_stand_passed": len(
        {row["start_index"] for row in rows if row["stand_passed"]}
      ),
    }
  report["per_pose_class"] = per_pose_class
  cfg.output.parent.mkdir(parents=True, exist_ok=True)
  with cfg.output.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
    stream.write("\n")
  print(
    json.dumps({key: value for key, value in report.items() if key != "rows"}),
    flush=True,
  )


def main() -> None:
  run(tyro.cli(Config))


if __name__ == "__main__":
  main()
