"""Improve the floor-to-support prefix while holding the successful Q1 lift controller fixed."""

import argparse
import json
import multiprocessing
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from diagnose_q1_floor_handoff import ROOT

if TYPE_CHECKING:
  from probe_q1_floor_teacher import Prefix


@dataclass
class TrialStart:
  label: str
  bank: Path
  previous: dict
  prefix: "Prefix"


def read(path):
  return json.loads(path.read_text())


def save(path, value):
  path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_experiment(source, work):
  from probe_q1_floor_teacher import read_prefixes
  from q1_lift_case import exact_prefix, load_case

  from supermimic.recovery_deep_distill import digest
  from supermimic.recovery_lift_feedback import FeedbackParams
  from supermimic.robot import Q1Robot

  cfg, case, former_prefix = load_case(source / "case", work)
  summary = read(source / "summary.json")
  detail = read(source / "replay-details.json")
  if not summary["stood_on_both"]:
    raise ValueError("Expected verified stands on the source and lift tuning start")
  lift = FeedbackParams(**summary["selected_parameters"])
  anchors = [
    TrialStart(
      "source", cfg.starts, detail["reference_feedback"], exact_prefix(cfg, case)
    ),
    TrialStart("previous-lift", cfg.starts, detail["selected"], former_prefix),
  ]
  alt = Path(summary["demonstration"])
  with np.load(alt, allow_pickle=False) as demo:
    if (
      not bool(demo["stand_passed"].item())
      or demo["consecutive_standing_steps"].item() < 100
      or demo["source_starts_sha256"].item() != digest(cfg.starts)
      or demo["source_candidate_sha256"].item() != digest(former_prefix.source)
      or demo["source_start_index"].item() != anchors[1].previous["start_index"]
      or json.loads(demo["feedback_params_json"].item()) != asdict(lift)
      or demo["micro_reference_sha256"].item() != digest(cfg.demo)
    ):
      raise ValueError("The alternate reference must be the selected verified recovery")
  transfer = source / "transfer"
  bank = transfer / "starts.npz"
  prior = read(transfer / "summary.json")
  bank_hash, demo_hash = digest(bank), digest(cfg.demo)
  if (
    bank_hash != prior["starts_sha256"]
    or prior["starts"] != 4
    or read(transfer / "protocol.json")["feedback_params"] != asdict(lift)
  ):
    raise ValueError("Expected the four starts already evaluated with this lift")
  robot_hash = Q1Robot(cfg.robot_xml).asset_sha256
  dev = []
  for pair in read(transfer / "replays.json"):
    row = pair["feedback"]
    index = row["start_index"]
    path = transfer / f"start-{index}" / "nominal.npz"
    ((recorded_index, prefix),) = read_prefixes(
      path, bank_hash, robot_hash, demo_hash, 5
    )
    if (
      index != recorded_index
      or prefix.arm != row["arm"]
      or len(prefix.actions) != row["prefix_length"]
    ):
      raise ValueError(
        "The saved nominal floor commands do not match the evaluated start"
      )
    dev.append(TrialStart(f"near-{index}", bank, row, prefix))
  if sorted(start.previous["start_index"] for start in dev) != [1, 2, 3, 4]:
    raise ValueError("Missing or duplicate physical start in previous transfer")
  return cfg, lift, alt, anchors, dev


def run_arm(cfg, start, lift, alt, spec, directory=None):
  from probe_q1_floor_teacher import verify_start
  from q1_floor_references import choose_floor_demo

  from supermimic.recovery_floor_tracking import FloorTrackingParams
  from supermimic.recovery_lift_feedback import FEEDBACK_VARIANT

  index = start.previous["start_index"]
  params, reference = None, None
  if spec is not None:
    params = FloorTrackingParams(**spec["parameters"])
    reference = choose_floor_demo(
      start.bank, index, cfg.demo, alt, spec["reference_mode"]
    )
  (row,) = verify_start(
    replace(cfg, starts=start.bank, trace_dir=directory or cfg.trace_dir),
    index,
    start.previous["start_kind"],
    [start.prefix],
    micro_variant=FEEDBACK_VARIANT,
    feedback_params=lift,
    floor_params=params,
    floor_demo=reference,
    score_floor=True,
    lightweight=directory is None,
    save_pose_trace=directory is not None,
  )
  return row


def proposals(count, seed, previous=()):
  from supermimic.recovery_floor_tracking import (
    FLOOR_TRACKING_BOUNDS,
    FloorTrackingParams,
  )

  bounds = FLOOR_TRACKING_BOUNDS
  keys = list(bounds)
  low, high = np.asarray(list(bounds.values())).T
  center = asdict(FloorTrackingParams())
  rng = np.random.default_rng(seed)
  unit = np.stack(
    [(rng.permutation(count) + rng.random(count)) / count for _ in keys], axis=1
  )
  vectors = low + unit * (high - low)
  candidates = []
  for i, vector in enumerate(vectors):
    mode = ("original", "nearest")[i % 2]
    if previous and i < count * 0.67:
      parent = previous[i % min(3, len(previous))]
      ref = np.array([parent["parameters"][k] for k in keys])
      vector = np.clip(ref + rng.normal(0, 0.13, len(keys)) * (high - low), low, high)
      mode = parent["reference_mode"]
    elif not previous and i < 8:
      base = dict(center)
      if 2 <= i < 4:
        base.update(joint_gain=0.30, velocity_gain=0.025)
      elif 4 <= i < 6:
        base.update(
          start_fraction=0.60,
          joint_gain=0.35,
          tilt_gain=0.25,
          phase_lock=0.50,
          velocity_gain=0.018,
        )
      elif i >= 6:
        base.update(start_fraction=0.70, phase_lock=0.55)
      vector = [base[k] for k in keys]
    candidates.append(
      dict(
        reference_mode=mode, parameters=dict(zip(keys, map(float, vector), strict=True))
      )
    )
  return candidates


def outcome(row):
  return (
    row["first_support_handoff_step"] is not None,
    row["first_micro_lift_step"] is not None,
    row["stand_passed"],
  )


def counts(rows):
  return {
    "support": sum(r["first_support_handoff_step"] is not None for r in rows),
    "lift": sum(r["first_micro_lift_step"] is not None for r in rows),
    "stood": sum(r["stand_passed"] for r in rows),
  }


def merit(rows, baselines):
  gained = sum(
    row["stand_passed"] and not old["stand_passed"]
    for old, row in zip(baselines, rows, strict=True)
  )
  lost = sum(
    old["stand_passed"] and not row["stand_passed"]
    for old, row in zip(baselines, rows, strict=True)
  )
  return (
    int(gained > 0 and lost == 0),
    gained - lost,
    gained,
    counts(rows)["support"],
    sum(r["longest_basin_steps"] for r in rows),
    sum(r["best_floor_window_quality"] for r in rows),
  )


def check_baseline(previous, row):
  fields = (
    "start_index",
    "stand_passed",
    "first_support_handoff_step",
    "first_micro_lift_step",
    "failure",
    "evaluated_steps",
    "longest_strict_stand_steps",
    "longest_basin_steps",
  )
  for k in fields:
    if row[k] != previous[k]:
      raise ValueError(
        f"The fixed-lift baseline differs from the previous replay at {k}: {row[k]} vs {previous[k]}"
      )


def compact(row):
  fields = (
    "first_support_handoff_step",
    "first_micro_lift_step",
    "stand_passed",
    "failure",
    "longest_basin_steps",
    "longest_strict_stand_steps",
    "best_floor_window_quality",
    "best_floor_window_end_step",
    "best_floor_window_failed_checks",
    "loaded_bilateral_prefix_steps",
    "prefix_contact_failure_steps",
    "gate_failure_steps",
  )
  return {k: row[k] for k in fields}


def run(args):
  import torch
  from check_q1_floor_transfer import validate_floor_transfer
  from render_q1_lift_pair import render_lift_pair

  from supermimic.recovery_floor_tracking import FloorTrackingParams
  from supermimic.recovery_token_actor import load_demonstration
  from supermimic.robot import Q1Robot

  torch.set_num_threads(1)
  begin = time.monotonic()
  source = args.lift_dir.resolve()
  work = Path(tempfile.mkdtemp(prefix="floor-tracking-", dir=source))
  print(f"地面动作对照目录 {work}", flush=True)
  cfg, lift, alt, anchors, dev = load_experiment(source, work)
  starts = anchors + dev
  trials = []
  winner = None
  with ProcessPoolExecutor(
    args.workers, mp_context=multiprocessing.get_context("spawn")
  ) as pool:

    def submit(start, spec):
      return pool.submit(run_arm, cfg, start, lift, alt, spec)

    baselines = [j.result() for j in [submit(s, None) for s in starts]]
    for start, row in zip(starts, baselines, strict=True):
      check_baseline(start.previous, row)
    base = baselines[len(anchors) :]
    save(
      work / "baseline.json",
      dict(zip([s.label for s in starts], baselines, strict=True)),
    )
    print(
      json.dumps(
        {
          "reproduced_development": counts(base),
          "reproduced_anchor_stands": counts(baselines[:2])["stood"],
        }
      ),
      flush=True,
    )
    for generation in range(args.rounds):
      previous = [
        t["controller"] for t in sorted(trials, key=lambda t: t["rank"], reverse=True)
      ]
      specs = proposals(args.population, args.seed + generation, previous)
      pending = [[submit(s, p) for s in dev] for p in specs]
      batch = []
      for p, jobs in zip(specs, pending, strict=True):
        rows = [j.result() for j in jobs]
        batch.append(
          {
            "controller": p,
            "development": [compact(r) for r in rows],
            "rank": merit(rows, base),
            "generation": generation + 1,
          }
        )
      trials.extend(batch)
      # A development win must preserve every known standing pose, including the
      # two anchors. Only that frozen controller may see new validation starts.
      for trial in sorted(batch, key=lambda t: t["rank"], reverse=True):
        if not trial["rank"][0]:
          break
        checked = [
          j.result() for j in [submit(s, trial["controller"]) for s in anchors]
        ]
        trial["anchors"] = [compact(r) for r in checked]
        if all(r["stand_passed"] for r in checked):
          winner = trial
          break
      save(work / "trials.json", trials)
      best = max(trials, key=lambda t: t["rank"])
      print(
        json.dumps(
          {
            "round": generation + 1,
            "trials": len(trials),
            "best_development": counts(best["development"]),
            "preserved_known_stands_and_gained": winner is not None,
          }
        ),
        flush=True,
      )
      if winner is not None:
        break

  selected = winner or best
  # Always retain one inspectable recovery or near miss from a failed baseline.
  former_misses = [i for i, r in enumerate(base) if not r["stand_passed"]]
  index = max(
    former_misses or range(len(dev)),
    key=lambda i: (
      outcome(selected["development"][i])[::-1],
      selected["development"][i]["best_floor_window_quality"]
      - base[i]["best_floor_window_quality"],
    ),
  )
  start = dev[index]
  old = run_arm(cfg, start, lift, alt, None, work / "comparison-original")
  new = run_arm(
    cfg, start, lift, alt, selected["controller"], work / "comparison-tracked"
  )
  check_baseline(base[index], old)
  if compact(new) != selected["development"][index]:
    raise ValueError("The chosen floor controller did not reproduce its search result")
  # Retain observed development recoveries, including a per-start teacher that
  # fails elsewhere. A trajectory and a controller that generalizes are distinct outputs.
  demonstrations = {
    s.label: s.previous["trace"] for s in starts if s.previous["stand_passed"]
  }
  for i, s in enumerate(dev):
    if s.label in demonstrations:
      continue
    if i == index and new["stand_passed"]:
      demonstrations[s.label] = new["trace"]
      continue
    success = next(
      (t for t in (selected, *trials) if t["development"][i]["stand_passed"]), None
    )
    if success is not None:
      replay = run_arm(
        cfg, s, lift, alt, success["controller"], work / ("recovered-" + s.label)
      )
      if compact(replay) != success["development"][i]:
        raise ValueError(
          f"The successful floor trajectory for {s.label} did not reproduce"
        )
      demonstrations[s.label] = replay["trace"]
  robot = Q1Robot(cfg.robot_xml)
  manifest = {
    label: {"path": path, "sha256": load_demonstration(Path(path), robot, "cpu").sha256}
    for label, path in demonstrations.items()
  }
  save(work / "development-demonstrations.json", manifest)
  gif = work / "comparison.gif"
  render_lift_pair(
    cfg.robot_xml,
    old,
    new,
    gif,
    labels=("Nominal floor", "Tracked floor"),
    details=(
      "fixed lift feedback",
      selected["controller"]["reference_mode"] + " floor reference",
    ),
  )
  result = dict(
    work_dir=str(work),
    trials=len(trials),
    development_starts=len(dev),
    baseline=counts(base),
    selected=counts(selected["development"]),
    gained_starts=[
      s.label
      for s, a, b in zip(dev, base, selected["development"], strict=True)
      if b["stand_passed"] and not a["stand_passed"]
    ],
    lost_starts=[
      s.label
      for s, a, b in zip(dev, base, selected["development"], strict=True)
      if a["stand_passed"] and not b["stand_passed"]
    ],
    promoted=winner is not None,
    selected_controller=selected["controller"],
    diagnostic_start=start.label,
    comparison_gif=str(gif),
    demonstration=new.get("trace"),
    diagnostic_old=compact(old),
    diagnostic_new=compact(new),
    fresh_nearby=None,
    development_demonstration_count=len(manifest),
    demonstration_manifest=str(work / "development-demonstrations.json"),
  )
  save(work / "selection.json", result)
  if winner is not None:
    holdout = validate_floor_transfer(
      cfg,
      lift,
      FloorTrackingParams(**selected["controller"]["parameters"]),
      work / "transfer",
      alternate_demo=alt,
      reference_mode=selected["controller"]["reference_mode"],
      previous_banks=[
        source / "case/excluded.npz",
        source / "transfer/starts.npz",
        cfg.starts,
      ],
      workers=min(8, args.workers),
    )
    result["fresh_nearby"] = {
      k: holdout[k] for k in ("starts", "nominal", "selected", "paired")
    }
  result["elapsed_seconds"] = round(time.monotonic() - begin, 1)
  save(work / "summary.json", result)
  print(json.dumps(result, allow_nan=False), flush=True)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--lift-dir", type=Path, required=True)
  parser.add_argument("--workers", type=int, default=12)
  parser.add_argument("--population", type=int, default=12)
  parser.add_argument("--rounds", type=int, default=2)
  parser.add_argument("--seed", type=int, default=66803)
  args = parser.parse_args()
  if min(args.workers, args.population, args.rounds) < 1 or args.seed < 0:
    parser.error(
      "Positive worker and search budgets and a nonnegative seed are required"
    )
  sys.path.insert(0, str(ROOT / "src"))
  os.environ.update(CUDA_VISIBLE_DEVICES="", MUJOCO_GL="disable", OMP_NUM_THREADS="1")
  os.environ.pop("PYOPENGL_PLATFORM", None)
  run(args)


if __name__ == "__main__":
  main()
