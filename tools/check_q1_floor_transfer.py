"""Paired test of a frozen ground-to-support policy on unseen settled Q1 face-up starts."""

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from check_q1_lift_transfer import disjoint_neighbors, nominal_prefix
from probe_q1_floor_teacher import ProbeConfig, prepare_neighborhood, verify_start

from supermimic.recovery_deep_distill import digest
from supermimic.recovery_lift_feedback import FEEDBACK_VARIANT

# Fixed before inspecting any transfer results. Selection uses other bank(s).
VALIDATION_SEED = 93157
NEIGHBORS = 8


def replay_floor_pair(
  cfg, index, lift_params, floor_params, alternate_demo, reference_mode, settle_steps
):
  from q1_floor_references import choose_floor_demo

  torch.set_num_threads(1)
  cfg.trace_dir.mkdir()
  prefix = nominal_prefix(cfg, index, settle_steps)
  common = dict(
    micro_variant=FEEDBACK_VARIANT,
    feedback_params=lift_params,
    score_floor=True,
    save_pose_trace=True,
  )
  kind = "perturbed_reference"

  def replay(arm, **kwargs):
    (record,) = verify_start(
      replace(cfg, trace_dir=cfg.trace_dir / arm),
      index,
      kind,
      [prefix],
      **common,
      **kwargs,
    )
    return record

  nominal = replay("nominal")
  floor_demo = cfg.demo
  if floor_params is None:
    selected = nominal
  else:
    floor_demo = choose_floor_demo(
      cfg.starts, index, cfg.demo, alternate_demo, reference_mode
    )
    selected = replay("selected", floor_params=floor_params, floor_demo=floor_demo)
    with (
      np.load(nominal["pose_trace"], allow_pickle=False) as a,
      np.load(selected["pose_trace"], allow_pickle=False) as b,
    ):
      np.testing.assert_array_equal(a["qpos"][0], b["qpos"][0])
    if (
      nominal["prefix_length"] != selected["floor_action_budget"]
      or nominal["feedback_params"] != selected["feedback_params"]
    ):
      raise ValueError(
        "Paired floor replay changed the prefix budget or lift controller"
      )
  return {
    "start_index": index,
    "selected_floor_demo": str(floor_demo),
    "nominal": nominal,
    "selected": selected,
  }


def paired_counts(rows, expected):
  if sorted(r["start_index"] for r in rows) != list(range(1, expected + 1)):
    raise ValueError("A paired test needs exactly one pair per new start")
  sets = {}
  for arm in ("nominal", "selected"):
    sets[arm] = {
      "support": {
        r["start_index"]
        for r in rows
        if r[arm]["first_support_handoff_step"] is not None
      },
      "lift": {
        r["start_index"] for r in rows if r[arm]["first_micro_lift_step"] is not None
      },
      "stood": {r["start_index"] for r in rows if r[arm]["stand_passed"]},
    }
    if not sets[arm]["stood"] <= sets[arm]["lift"] <= sets[arm]["support"]:
      raise ValueError("A standing trajectory requires both support and lift handoffs")
  result = {
    arm: {k: len(ids) for k, ids in stages.items()} for arm, stages in sets.items()
  }
  result["paired"] = {}
  for stage, control in sets["nominal"].items():
    trial = sets["selected"][stage]
    result["paired"][stage] = {
      "gained": sorted(trial - control),
      "lost": sorted(control - trial),
      "both": len(control & trial),
      "neither": expected - len(control | trial),
    }
  return result


def validate_floor_transfer(
  cfg: ProbeConfig,
  lift_params,
  floor_params,
  out: Path,
  *,
  alternate_demo: Path,
  reference_mode: str,
  previous_banks,
  workers=8,
  settle_steps=50,
):
  """Freeze the lift, floor policy and reference selector before drawing the transfer bank."""
  if workers < 1 or settle_steps < 0:
    raise ValueError("Positive worker count and nonnegative settling budget required")
  started = time.monotonic()
  out.mkdir(parents=True, exist_ok=False)
  excluded = list(dict.fromkeys([cfg.starts, *previous_banks]))
  protocol = {
    "starts": NEIGHBORS,
    "validation_seed": VALIDATION_SEED,
    "start_kind": "new_settled_face_up_neighbors",
    "reference_mode": reference_mode,
    "selected_is_nominal": floor_params is None,
    "floor_params": None if floor_params is None else asdict(floor_params),
    "frozen_lift_params": asdict(lift_params),
    "settle_steps": settle_steps,
    "source_demo_sha256": digest(cfg.demo),
    "alternate_demo_sha256": digest(alternate_demo),
    "micro_checkpoint_sha256": digest(cfg.micro_checkpoint),
    "deep_checkpoint_sha256": digest(cfg.deep_checkpoint),
    "deep_starts_sha256": digest(cfg.deep_starts),
    "previous_bank_sha256": {str(p): digest(p) for p in excluded},
  }

  def save(name, value):
    (out / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")

  save("protocol.json", protocol)
  starts = out / "starts.npz"
  generation = prepare_neighborhood(
    cfg.robot_xml, cfg.demo, starts, neighbors=NEIGHBORS, seed=VALIDATION_SEED
  )
  disjoint_neighbors(starts, excluded, expected=NEIGHBORS)
  jobs = [
    (
      replace(cfg, starts=starts, trace_dir=out / f"start-{i}"),
      i,
      lift_params,
      floor_params,
      alternate_demo,
      reference_mode,
      settle_steps,
    )
    for i in range(1, NEIGHBORS + 1)
  ]
  if workers == 1:
    rows = [replay_floor_pair(*j) for j in jobs]
  else:
    with ProcessPoolExecutor(
      min(NEIGHBORS, workers), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
      pending = [pool.submit(replay_floor_pair, *j) for j in jobs]
      rows = [p.result() for p in pending]
  save("replays.json", rows)
  metrics = (
    "first_support_handoff_step",
    "first_micro_lift_step",
    "stand_passed",
    "longest_basin_steps",
    "longest_strict_stand_steps",
    "failure",
    "trace",
  )
  result = {
    "starts": NEIGHBORS,
    "seed": VALIDATION_SEED,
    "starts_sha256": digest(starts),
    "protocol_sha256": digest(out / "protocol.json"),
    "generation": generation,
    "replays": str(out / "replays.json"),
    "protocol": str(out / "protocol.json"),
    **paired_counts(rows, NEIGHBORS),
    "rows": [
      {
        "start_index": r["start_index"],
        "selected_floor_demo": r["selected_floor_demo"],
        **{arm: {k: r[arm].get(k) for k in metrics} for arm in ("nominal", "selected")},
      }
      for r in rows
    ],
    "elapsed_seconds": round(time.monotonic() - started, 2),
  }
  save("summary.json", result)
  return result
