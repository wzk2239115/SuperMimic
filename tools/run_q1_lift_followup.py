"""Replay a verified Q1 floor prefix and compare lift controllers at the same live handoff."""

import argparse
import json
import multiprocessing
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from diagnose_q1_floor_handoff import ROOT, XML, original_policies


def archived_prefix(row, cfg, report):
  from probe_q1_floor_teacher import Prefix, read_prefixes

  from supermimic.recovery_deep_distill import digest

  index = row["start_index"]
  with np.load(cfg.starts, allow_pickle=False) as bank:
    if str(bank["start_kind"][index]) != row["start_kind"]:
      raise ValueError("Start kind does not match the previous CPU replay")
    count = len(bank["qpos"])
    robot_hash = str(bank["asset_sha256"].item())
  if row["arm"] == "raw_demo":
    with np.load(cfg.demo, allow_pickle=False) as ref:
      raw = ref["actions"][ref["phase_ids"] == 0].astype(np.float32)
    hold = row["prefix_length"] - len(raw)
    if hold < 0:
      raise ValueError("Reported raw sequence ends before the archived prefix")
    return Prefix(cfg.demo, 0, "raw_demo", np.pad(raw, ((0, hold), (0, 0))))
  path = Path(row["candidate_file"])
  if report["candidate_files"].get(str(path)) != digest(path):
    raise ValueError(f"The selected candidate archive has changed: {path}")
  prefixes = read_prefixes(
    path, report["starts_sha256"], robot_hash, report["demonstration_sha256"], count
  )
  matches = [
    p
    for i, p in prefixes
    if i == index and p.row == row["candidate_row"] and p.arm == row["arm"]
  ]
  if len(matches) != 1 or len(matches[0].actions) != row["prefix_length"]:
    raise ValueError("Cannot identify the original CPU-tested prefix")
  return matches[0]


def replay(cfg, previous, prefix, variant):
  from probe_q1_floor_teacher import verify_start

  directory = cfg.trace_dir / variant
  directory.mkdir(parents=True, exist_ok=False)
  (row,) = verify_start(
    replace(cfg, trace_dir=directory),
    previous["start_index"],
    previous["start_kind"],
    [prefix],
    micro_variant=variant,
    save_pose_trace=True,
  )
  return row


def matched_handoff(control, trial):
  """Require identical pre-intervention physics, even for an unsuccessful lift."""
  if (
    control["start_index"] != trial["start_index"]
    or control["arm"] != trial["arm"]
    or control["first_support_handoff_step"] != trial["first_support_handoff_step"]
  ):
    raise ValueError("The physical start, stored prefix or handoff time changed")
  a, b = control["handoff_support"], trial["handoff_support"]
  if a is None or b is None or a.keys() != b.keys():
    raise ValueError("Missing live handoff measurements")
  for key in a:
    if key == "other_contacts":
      same = list(a[key]) == list(b[key])
    elif a[key] is None or b[key] is None:
      same = a[key] == b[key]
    else:
      same = np.allclose(a[key], b[key], rtol=1e-7, atol=1e-8)
    if not same:
      raise ValueError(
        f"Handoff measurement {key} differs before the first lift command"
      )

  if control.get("pose_trace") and trial.get("pose_trace"):
    end = control["first_support_handoff_step"] + 1
    with (
      np.load(control["pose_trace"], allow_pickle=False) as first,
      np.load(trial["pose_trace"], allow_pickle=False) as second,
    ):
      if not np.allclose(
        first["qpos"][:end], second["qpos"][:end], atol=1e-10, rtol=0
      ) or not np.array_equal(
        first["handoff_setpoint_rad"], second["handoff_setpoint_rad"]
      ):
        raise ValueError("Pre-handoff poses or the applied handoff setpoint differ")


def reproduce(previous, frozen):
  matched_handoff(previous, frozen)
  for key in (
    "first_micro_lift_step",
    "longest_micro_lift_steps",
    "longest_strict_stand_steps",
    "controller_phase_steps",
    "stand_passed",
    "failure",
    "evaluated_steps",
  ):
    if previous[key] != frozen[key]:
      raise ValueError(f"Frozen teacher replay differs from the saved result in {key}")


def entry_comparison(reference, new):
  """Compare geometry at each run's causal switch, independent of floor yaw/translation."""
  q, targets = [], []
  for row in (reference, new):
    with np.load(row["pose_trace"], allow_pickle=False) as trace:
      q.append(trace["qpos"][row["first_support_handoff_step"], 7:])
      targets.append(trace["handoff_setpoint_rad"])
      names = trace["robot_joint_names"].tolist()
  difference = q[1] - q[0]
  return {
    "reference_height_m": reference["handoff_support"]["height_m"],
    "new_height_m": new["handoff_support"]["height_m"],
    "reference_margin_m": reference["handoff_support"]["capture_margin_m"],
    "new_margin_m": new["handoff_support"]["capture_margin_m"],
    "joint_rms_difference_rad": float(np.sqrt(np.mean(difference**2))),
    "setpoint_rms_difference_rad": float(
      np.sqrt(np.mean((targets[1] - targets[0]) ** 2))
    ),
    "largest_joint_differences_rad": {
      names[i]: float(difference[i]) for i in np.argsort(-np.abs(difference))[:3]
    },
  }


def projection(row):
  summary = {
    k: row[k]
    for k in (
      "micro_variant",
      "stand_passed",
      "failure",
      "first_support_handoff_step",
      "first_micro_lift_step",
      "longest_micro_lift_steps",
      "longest_strict_stand_steps",
      "controller_phase_steps",
      "micro_lift_in_band_failure_steps",
      "peak_supported_micro_height_m",
    )
  }
  summary["trace"] = row.get("trace")
  sample = row["last_micro_measurement"]
  if sample:
    summary["last_lift_frame"] = {
      k: sample[k]
      for k in (
        "micro_step",
        "height_m",
        "foot_load_bw",
        "other_contacts",
        "capture_margin_m",
        "failed_lift_checks",
      )
    }
  return summary


def run(args):
  import torch
  from probe_q1_floor_teacher import ProbeConfig
  from render_q1_lift_pair import render_lift_pair

  from supermimic.recovery_deep_distill import digest
  from supermimic.recovery_lift_tracking import BASELINE, VARIANTS

  torch.set_num_threads(1)
  source = args.search_dir.resolve()
  report = json.loads((source / "verified.json").read_text())
  prior_control = json.loads((source / "control.json").read_text())
  _, demo, micro, deep, refs, _ = original_policies(source.parent, args)
  files = dict(
    starts_sha256=source / "starts.npz",
    demonstration_sha256=demo,
    micro_checkpoint_sha256=micro,
    deep_checkpoint_sha256=deep,
    deep_starts_sha256=refs,
  )
  for key, path in files.items():
    if not digest(path) == report[key] == prior_control[key]:
      raise ValueError(f"Source file does not match both original reports: {path}")
  for saved in [report, prior_control]:
    if (
      saved["support_handoff_dwell_steps"],
      saved["required_capture_margin_m"],
      saved["required_stand_steps"],
      saved["episode_horizon"],
    ) != (10, 0.005, 100, 1800):
      raise ValueError("The earlier experiment used different gates or horizon")
  root = Path(tempfile.mkdtemp(prefix="lift-replay-", dir=source))
  print(f"抬身对照目录 {root}", flush=True)
  started = time.monotonic()
  cfg = ProbeConfig(XML, source / "starts.npz", demo, micro, refs, deep, root)
  targets = [
    r
    for r in report["rows"]
    if r["start_index"] != 0
    and r["first_support_handoff_step"] is not None
    and r["first_micro_lift_step"] is None
  ]
  exact = prior_control["exact_reference"]
  if not exact or not exact["stand_passed"]:
    raise ValueError(
      "This comparison needs the previously successful live source control"
    )
  exact_prefix = archived_prefix(exact, cfg, prior_control)
  original_cfg = replace(cfg, trace_dir=root / "reference")
  original = replay(original_cfg, exact, exact_prefix, BASELINE)
  reproduce(exact, original)
  result = {
    "source_verified_sha256": digest(source / "verified.json"),
    "work_dir": str(root),
    "exact_reference_stood": original["stand_passed"],
    "cases": [],
  }
  full_cases = []
  reference_checks = {}
  for n, saved in enumerate(targets):
    directory = root / f"case-{n:02d}"
    case_cfg = replace(cfg, trace_dir=directory)
    prefix = archived_prefix(saved, cfg, report)
    frozen = replay(case_cfg, saved, prefix, BASELINE)
    reproduce(saved, frozen)
    variants = [v for v in VARIANTS if v != BASELINE]
    with ProcessPoolExecutor(
      min(args.workers, len(variants)), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
      jobs = [pool.submit(replay, case_cfg, saved, prefix, v) for v in variants]
      trials = [j.result() for j in jobs]
    for row in trials:
      matched_handoff(frozen, row)
    best = max(
      trials,
      key=lambda r: (
        r["stand_passed"],
        r["longest_strict_stand_steps"],
        r["first_micro_lift_step"] is not None,
        r["longest_micro_lift_steps"],
        r["micro_lift_supported_in_band_steps"],
      ),
    )
    if best["stand_passed"] and best["micro_variant"] not in reference_checks:
      check = replay(original_cfg, exact, exact_prefix, best["micro_variant"])
      matched_handoff(original, check)
      reference_checks[best["micro_variant"]] = check
    gif = directory / "comparison.gif"
    render_lift_pair(XML, frozen, best, gif)
    wins = [r for r in trials if r["stand_passed"]]
    result["cases"].append(
      {
        "start_index": saved["start_index"],
        "start_kind": saved["start_kind"],
        "prefix": saved["arm"],
        "entry_compared_to_reference": entry_comparison(original, frozen),
        "frozen": projection(frozen),
        "best_alternative": projection(best),
        "variants_tried": len(trials),
        "variants_completed_lift": sum(
          r["first_micro_lift_step"] is not None for r in trials
        ),
        "variants_stood": len(wins),
        "comparison_gif": str(gif),
        **(
          {"jupyter_path": str(gif.relative_to("/home/jovyan"))}
          if gif.is_relative_to("/home/jovyan")
          else {}
        ),
      }
    )
    full_cases.append({"baseline": frozen, "variants": trials})
  result["physical_starts_tested"] = len(
    {r["baseline"]["start_index"] for r in full_cases}
  )
  result["physical_starts_stood"] = len(
    {
      c["baseline"]["start_index"]
      for c in full_cases
      if any(r["stand_passed"] for r in c["variants"])
    }
  )
  result["winning_variants_rechecked_on_reference"] = {
    variant: row["stand_passed"] for variant, row in reference_checks.items()
  }
  result["elapsed_seconds"] = round(time.monotonic() - started, 1)
  (root / "replays.json").write_text(
    json.dumps(
      {
        "reference": original,
        "winning_variants_on_reference": reference_checks,
        "cases": full_cases,
      },
      indent=2,
      allow_nan=False,
    )
    + "\n"
  )
  (root / "summary.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )
  print(json.dumps(result, allow_nan=False), flush=True)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--search-dir", type=Path, required=True)
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--micro-checkpoint", type=Path)
  parser.add_argument("--deep-checkpoint", type=Path)
  parser.add_argument("--deep-starts", type=Path)
  args = parser.parse_args()
  if args.workers < 1:
    parser.error("Use a positive number of CPU workers")
  sys.path.insert(0, str(ROOT / "src"))
  os.environ.update(
    {"CUDA_VISIBLE_DEVICES": "", "MUJOCO_GL": "disable", "OMP_NUM_THREADS": "1"}
  )
  os.environ.pop("PYOPENGL_PLATFORM", None)
  run(args)


if __name__ == "__main__":
  main()
