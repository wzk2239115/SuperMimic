"""Measure floor-to-standing recovery from independent Q1 falls in CPU MuJoCo."""

import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import tyro

from supermimic.recovery_bridge_eval import Support, SupportMeter
from supermimic.recovery_deep_distill import digest
from supermimic.recovery_deep_teacher import STAND_STEPS
from supermimic.recovery_floor import FLOOR_CLASSES, FloorRecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_token_actor import FloorActorCritic
from supermimic.recovery_train import checkpoint_on, policy_from_checkpoint
from supermimic.robot import Q1Robot

TOKENS = ("roll", "lift", "stand")


@dataclass
class Config:
  robot_xml: Path
  starts: Path
  checkpoint: Path
  output: Path
  train_starts: Path | None = None
  """When provided, verify the training archive fingerprint and disjoint poses."""
  episode_steps: int | None = None
  """Optional cross-check of the full floor-to-stand evaluation horizon."""
  trace_dir: Path | None = None
  """Save every successful replay and the first example from each pose class."""
  required_stand_steps: int = field(default=STAND_STEPS, kw_only=True)
  """Extend the observation tail for longer holds with the original deadline to begin standing."""
  workers: int = 1
  """CPU processes. Each runs its own MuJoCo world with one Torch thread."""


def pose_keys(path: Path) -> list[bytes]:
  # Match the Q1 height, body-frame gravity and joints, independent of XY, yaw,
  # quaternion sign or a small change in a settled pose's velocity.
  with np.load(path, allow_pickle=False) as data:
    qpos = data["qpos"].astype(np.float64)
  w, x, y, z = qpos[:, 3:7].T
  up = np.stack(
    (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), axis=1
  )
  pose = np.concatenate((qpos[:, 2:3], up, qpos[:, 7:]), axis=1)
  return [row.tobytes() for row in np.rint(pose * 1e5).astype(np.int64)]


def verify_banks(cfg: Config, training_digest: str) -> str:
  heldout_digest = digest(cfg.starts)
  if heldout_digest == training_digest:
    raise ValueError("Evaluation and training refer to the same bank")
  keys = pose_keys(cfg.starts)
  if len(set(keys)) != len(keys):
    raise ValueError("Evaluation bank contains duplicate physical poses")
  if cfg.train_starts is not None:
    if digest(cfg.train_starts) != training_digest:
      raise ValueError("--train-starts must be the bank used for this checkpoint")
    if set(keys).intersection(pose_keys(cfg.train_starts)):
      raise ValueError("Evaluation bank contains poses present in the training bank")
  return heldout_digest


def evaluation_horizon(cfg: Config, payload: dict) -> int:
  # A dedicated support policy can be trained on short episodes. Its full-chain
  # evaluation inherits the original floor policy's time budget at initialization.
  key = (
    "source_episode_steps"
    if payload.get("goal") == "support_handoff"
    else "episode_steps"
  )
  if key not in payload:
    raise ValueError(
      "Full-chain comparison requires a specialist initialized from a floor checkpoint"
    )
  horizon = int(payload[key])
  if horizon < STAND_STEPS or (
    cfg.episode_steps is not None and cfg.episode_steps != horizon
  ):
    raise ValueError(f"Expected a full floor evaluation horizon of {horizon} steps")
  if cfg.required_stand_steps < STAND_STEPS:
    raise ValueError("Cannot shorten the original strict hold")
  trained_hold = (
    payload["stand_steps"] if payload.get("goal") == "clean_recovery" else STAND_STEPS
  )
  return horizon + cfg.required_stand_steps - trained_hold


def strict_floor_standing(
  env: FloorRecoveryEnv, meter: SupportMeter, support: Support
) -> bool:
  """Confirm last-substep standing against contacts and pose at the integrated CPU state."""
  return (
    int(env.stand_count[0]) > 0
    and support.loaded
    and not support.other_contacts
    and support.torso_up_cos >= 0.94
    and float(meter.live.qpos[2]) > 0.40
    and bool((meter.live.qpos[env.knees] < 0.60).all())
  )


@torch.inference_mode()
def evaluate_rows(
  cfg: Config,
  indices: list[int],
  examples: set[int],
  controller_factory=None,
  *,
  env_class=FloorRecoveryEnv,
) -> list[dict]:
  torch.set_num_threads(1)
  robot = Q1Robot(cfg.robot_xml)
  starts = RecoveryStarts.load(cfg.starts, robot, "cpu")
  payload = checkpoint_on(cfg.checkpoint, robot, "cpu")
  episode_steps = evaluation_horizon(cfg, payload)
  env = env_class(robot, starts, 1, "cpu", episode_steps, cfg.required_stand_steps)
  model = policy_from_checkpoint(payload, env, "cpu")
  if not isinstance(model, FloorActorCritic):
    raise ValueError("Expected a token-conditioned floor recovery actor")
  meter = SupportMeter(env)
  new_controller = (
    controller_factory(cfg, env, model, meter) if controller_factory else None
  )
  ids = torch.zeros(1, dtype=torch.long)
  rows = []
  for index in indices:
    label = starts.labels[int(starts.class_ids[index])]
    obs, _ = env.reset(ids, torch.tensor([index]))
    controller = new_controller() if new_controller else None
    quiet = getattr(controller, "quiet_standing", None)
    initial = meter.read()
    if (
      initial.height_m > 0.25
      or initial.torso_up_cos > 0.72
      or not initial.other_contacts
    ):
      raise ValueError(f"Row {index} ({label}) is not a settled floor-start posture")
    qpos = [meter.live.qpos.copy()] if cfg.trace_dir else []
    contacts = [env._active_contacts()[0].numpy().copy()] if cfg.trace_dir else []
    sample = getattr(controller, "trace_sample", None) if cfg.trace_dir else None
    diagnostics = [sample(False)] if sample else []
    tokens: list[int] = []
    peak = initial.height_m
    supported_run = lift_run = stand_run = longest_stand = 0
    first_support = first_lift = first_stand = None
    numeric_failure = False
    for step in range(1, episode_steps + 1):
      if controller is None:
        action = model.deterministic(obs)
        token = int(model.token_ids(obs).item())
      else:
        action, token = controller.action(obs)
      if not torch.isfinite(action).all():
        numeric_failure = True
        break
      previous_time = meter.live.time
      try:
        obs, _, _, _, _ = env.step(action)
      except FloatingPointError:
        numeric_failure = True
        break
      # An unstable MuJoCo world can silently reset to qpos0 and appear upright.
      if (
        abs((meter.live.time - previous_time) - 0.02) > 1e-7
        or meter.live.warning.number.any()
      ):
        numeric_failure = True
        break
      tokens.append(token)
      flags = env.support_contacts[0].numpy()
      height = float(meter.live.qpos[2])
      peak = max(peak, height)
      if cfg.trace_dir:
        qpos.append(meter.live.qpos.copy())
        contacts.append(flags.copy())
      supported = lifted = standing = False
      support = None
      if flags[:2].all() and not flags[2]:
        support = meter.read()
        supported = support.loaded and not support.other_contacts
        lifted = supported and height >= 0.28 and support.torso_up_cos >= 0.80
        standing = strict_floor_standing(env, meter, support) and (
          quiet is None or quiet()
        )
      supported_run = supported_run + 1 if supported else 0
      lift_run = lift_run + 1 if lifted else 0
      stand_run = stand_run + 1 if standing else 0
      longest_stand = max(stand_run, longest_stand)
      if supported_run == 5 and first_support is None:
        first_support = step - 4
      if lift_run == 5 and first_lift is None:
        first_lift = step - 4
      if standing and first_stand is None:
        first_stand = step
      if controller is not None:
        controller.observe(step, flags, support)
      if sample:
        diagnostics.append(sample(standing))
      if stand_run == cfg.required_stand_steps or (
        controller is not None and controller.stop_reason
      ):
        break
    passed = stand_run == cfg.required_stand_steps and (
      controller is None or not controller.stop_reason
    )
    if numeric_failure:
      failure = "simulation_or_policy_error"
    elif passed:
      failure = None
    elif first_stand is not None:
      failure = "could_not_hold_stand"
    elif first_lift is not None:
      failure = "could_not_reach_stand"
    elif first_support is not None:
      failure = "could_not_lift_on_feet"
    else:
      failure = "could_not_establish_bilateral_support"
    row = {
      "start_index": index,
      "pose_class": label,
      "stand_passed": passed,
      "evaluated_steps": len(tokens),
      "longest_strict_stand_steps": longest_stand,
      "first_bilateral_support_step": first_support,
      "first_supported_lift_step": first_lift,
      "first_strict_stand_step": first_stand,
      "stand_confirmed_step": step if passed else None,
      "peak_pelvis_height_m": peak,
      "failure": failure,
      "token_steps": dict(Counter(TOKENS[t] for t in tokens)),
      "token_switches": sum(
        a != b for a, b in zip(tokens[:-1], tokens[1:], strict=True)
      ),
    }
    if controller is not None:
      row.update(controller.report())
      if not passed and not numeric_failure:
        row["failure"] = (
          controller.stop_reason or controller.horizon_reason() or failure
        )
    if cfg.trace_dir is not None and (passed or index in examples):
      path = cfg.trace_dir / f"fall_{index:04d}.npz"
      with path.open("xb") as stream:
        np.savez_compressed(
          stream,
          qpos=np.asarray(qpos, dtype=np.float32),
          floor_contacts=np.asarray(contacts),
          token_ids=np.asarray(tokens, dtype=np.int8),
          token_names=np.asarray(TOKENS),
          fps=50.0,
          robot_joint_names=np.asarray(robot.joint_names),
          robot_name="q1_v3",
          root_quat_order="wxyz",
          asset_sha256=robot.asset_sha256,
          start_index=index,
          pose_class=label,
          stand_passed=passed,
          **(
            {
              key: np.stack([frame[key] for frame in diagnostics])
              for key in diagnostics[0]
            }
            if diagnostics
            else {}
          ),
        )
      row["trace"] = str(path.resolve())
    rows.append(row)
  return rows


def aggregate(rows: list[dict]) -> dict:
  passed = sum(row["stand_passed"] for row in rows)
  return {
    "episodes": len(rows),
    "stand_passed": passed,
    "success_rate": passed / len(rows),
    "longest_strict_stand_steps": max(
      row["longest_strict_stand_steps"] for row in rows
    ),
    "failures": dict(Counter(row["failure"] for row in rows if row["failure"])),
  }


def run(
  cfg: Config,
  row_evaluator=evaluate_rows,
  *,
  experiment: dict | None = None,
  allowed_goals: tuple[str, ...] = ("floor_recovery",),
) -> dict:
  if cfg.workers < 1:
    raise ValueError("CPU worker count must be positive")
  if cfg.output.exists():
    raise FileExistsError(cfg.output)
  robot = Q1Robot(cfg.robot_xml)
  starts = RecoveryStarts.load(cfg.starts, robot, "cpu")
  if set(starts.labels).difference(FLOOR_CLASSES):
    raise ValueError("Evaluate only fallen starts from the six physical pose classes")
  payload = checkpoint_on(cfg.checkpoint, robot, "cpu")
  goal = payload.get("goal")
  if goal not in allowed_goals:
    raise ValueError(f"Expected one of {allowed_goals} for the floor controller")
  if goal == "support_handoff" and cfg.train_starts is None:
    raise ValueError("Provide the specialist training bank to check pose overlap")
  horizon = evaluation_horizon(cfg, payload)
  heldout_digest = verify_banks(cfg, payload["starts_sha256"])
  if cfg.trace_dir is not None:
    cfg.trace_dir.mkdir(parents=True, exist_ok=False)
  workers = min(cfg.workers, len(starts.states))
  indices = list(range(len(starts.states)))
  examples = {int(starts.pool((label,))[0]) for label in starts.labels}
  if workers == 1:
    rows = row_evaluator(cfg, indices, examples)
  else:
    with ProcessPoolExecutor(
      max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
      futures = [
        pool.submit(row_evaluator, cfg, indices[i::workers], examples)
        for i in range(workers)
      ]
      rows = sorted(
        (row for f in futures for row in f.result()), key=lambda r: r["start_index"]
      )
  summary = aggregate(rows)
  result = {
    "checkpoint": str(cfg.checkpoint),
    "update": payload.get("update"),
    "start_bank": str(cfg.starts),
    "heldout_sha256": heldout_digest,
    "training_sha256": payload["starts_sha256"],
    "checked_pose_overlap": cfg.train_starts is not None,
    "device": "cpu",
    "episode_steps": horizon,
    "training_episode_steps": int(payload["episode_steps"]),
    "prefix_goal": goal,
    "robot_asset_sha256": robot.asset_sha256,
    "checkpoint_sha256": digest(cfg.checkpoint),
    **(
      {
        key: payload[key]
        for key in ("source_checkpoint_sha256", "source_train_sha256", "source_update")
      }
      if goal == "support_handoff"
      else {}
    ),
    **(experiment or {}),
    "evaluated_starts": len(rows),
    "stand_passed": summary["stand_passed"],
    "success_rate": summary["success_rate"],
    "required_stand_steps": cfg.required_stand_steps,
    "per_pose_class": {
      label: aggregate([r for r in rows if r["pose_class"] == label])
      for label in starts.labels
    },
    "episodes": rows,
  }
  cfg.output.parent.mkdir(parents=True, exist_ok=True)
  with cfg.output.open("x") as stream:
    stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
  print(json.dumps({k: v for k, v in result.items() if k != "episodes"}), flush=True)
  return result


def main() -> None:
  run(tyro.cli(Config))


if __name__ == "__main__":
  main()
