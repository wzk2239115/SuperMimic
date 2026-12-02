"""Measure a frozen lift controller on four newly settled neighbors of the floor demonstration."""

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from probe_q1_floor_teacher import (
  Prefix,
  ProbeConfig,
  prepare_neighborhood,
  verify_start,
)
from run_q1_lift_followup import matched_handoff

from supermimic.recovery_basin import BasinRecoveryEnv
from supermimic.recovery_deep_distill import digest
from supermimic.recovery_fall_eval import pose_keys
from supermimic.recovery_lift_tracking import BASELINE
from supermimic.recovery_prefix_search import prefix_targets, roll
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot


def disjoint_neighbors(starts, excluded, *, expected=4):
  # Row zero is the demonstration reset used to generate the neighborhood.
  # Only the subsequent rows are evaluated and must be new.
  source, *neighbors = pose_keys(starts)
  if len(neighbors) != expected or len({source, *neighbors}) != expected + 1:
    raise ValueError(
      f"Expected the source plus {expected} distinct neighboring floor poses"
    )
  for bank in excluded:
    if set(neighbors).intersection(pose_keys(bank)):
      raise ValueError(f"Transfer starts overlap {bank}; use a fresh validation seed")


@torch.inference_mode()
def nominal_prefix(cfg: ProbeConfig, index: int, settle_steps: int) -> Prefix:
  """Recompute the zero-residual setpoint trajectory from this start's own actuator state."""
  robot = Q1Robot(cfg.robot_xml)
  starts = RecoveryStarts.load(cfg.starts, robot, "cpu")
  targets, actions, demo_hash = prefix_targets(cfg.demo, robot, "cpu")
  env = BasinRecoveryEnv(
    robot, starts, 1, "cpu", len(targets) + settle_steps, cfg.basin_steps
  )
  offset = torch.zeros((1, 1, env.action_dim))
  scores, streaks, sequences = roll(env, index, targets, actions, offset, settle_steps)
  path = cfg.trace_dir / "nominal.npz"
  with path.open("xb") as stream:
    np.savez_compressed(
      stream,
      actions=sequences.numpy(),
      start_indices=[index],
      score=scores.numpy(),
      is_nominal=[True],
      longest_ready_steps=streaks.numpy(),
      starts_sha256=digest(cfg.starts),
      demo_sha256=demo_hash,
      asset_sha256=robot.asset_sha256,
      fps=50,
    )
  return Prefix(path, 0, "target_tracking", sequences[0].numpy(), int(streaks.item()))


def replay_pair(cfg, params, index, settle_steps):
  from supermimic.recovery_lift_feedback import FEEDBACK_VARIANT

  torch.set_num_threads(1)
  cfg.trace_dir.mkdir()
  prefix = nominal_prefix(cfg, index, settle_steps)
  kind = "perturbed_reference"
  (control,) = verify_start(
    cfg, index, kind, [prefix], micro_variant=BASELINE, save_pose_trace=True
  )
  (trial,) = verify_start(
    cfg,
    index,
    kind,
    [prefix],
    micro_variant=FEEDBACK_VARIANT,
    feedback_params=params,
    save_pose_trace=True,
  )
  if control["first_support_handoff_step"] != trial["first_support_handoff_step"]:
    raise ValueError("Lift variant influenced the prefix")
  if control["first_support_handoff_step"] is None:
    # The comparison must include starts where no lift was ever attempted.
    with (
      np.load(control["pose_trace"], allow_pickle=False) as a,
      np.load(trial["pose_trace"], allow_pickle=False) as b,
    ):
      np.testing.assert_array_equal(a["qpos"], b["qpos"])
  else:
    matched_handoff(control, trial)
  return {"start_index": index, "original_micro": control, "feedback": trial}


def validate_transfer(
  cfg: ProbeConfig,
  params,
  out: Path,
  *,
  previous_banks,
  workers=4,
  settle_steps=50,
  seed=73531,
):
  """Apply the same fixed params and prefix recipe to every unseen start in one bank."""
  if workers < 1 or settle_steps < 0 or seed < 0:
    raise ValueError("Use positive workers and nonnegative settling time and seed")
  started = time.monotonic()
  out.mkdir(parents=True, exist_ok=False)
  excluded = list(dict.fromkeys([cfg.starts, *previous_banks]))
  protocol = {
    "feedback_params": asdict(params),
    "validation_seed": seed,
    "settle_steps": settle_steps,
    "previous_bank_sha256": {str(k): digest(k) for k in excluded},
    "demonstration_sha256": digest(cfg.demo),
    "micro_checkpoint_sha256": digest(cfg.micro_checkpoint),
    "deep_checkpoint_sha256": digest(cfg.deep_checkpoint),
    "deep_starts_sha256": digest(cfg.deep_starts),
  }
  (out / "protocol.json").write_text(
    json.dumps(protocol, indent=2, allow_nan=False) + "\n"
  )
  starts = out / "starts.npz"
  generation = prepare_neighborhood(
    cfg.robot_xml, cfg.demo, starts, neighbors=4, seed=seed
  )
  disjoint_neighbors(starts, excluded)
  jobs = [
    (replace(cfg, starts=starts, trace_dir=out / f"start-{i}"), params, i, settle_steps)
    for i in range(1, 5)
  ]
  if workers == 1:
    rows = [replay_pair(*job) for job in jobs]
  else:
    with ProcessPoolExecutor(
      min(4, workers), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
      pending = [pool.submit(replay_pair, *job) for job in jobs]
      rows = [p.result() for p in pending]

  (out / "replays.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
  result = {
    "starts": 4,
    "start_kind": "new_settled_face_up_neighbors",
    "starts_sha256": digest(starts),
    "protocol_sha256": digest(out / "protocol.json"),
    "protocol": str(out / "protocol.json"),
    "replays": str(out / "replays.json"),
    "generation": generation,
    "elapsed_seconds": round(time.monotonic() - started, 2),
  }
  for arm in ("original_micro", "feedback"):
    result[arm] = {
      "support": sum(
        pair[arm]["first_support_handoff_step"] is not None for pair in rows
      ),
      "lift": sum(pair[arm]["first_micro_lift_step"] is not None for pair in rows),
      "stood": sum(pair[arm]["stand_passed"] for pair in rows),
    }
  result["rows"] = [
    {
      "start_index": pair["start_index"],
      **{
        arm: {
          k: pair[arm].get(k)
          for k in (
            "first_support_handoff_step",
            "first_micro_lift_step",
            "stand_passed",
            "failure",
            "trace",
          )
        }
        for arm in ("original_micro", "feedback")
      },
    }
    for pair in rows
  ]
  (out / "summary.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )
  return result
