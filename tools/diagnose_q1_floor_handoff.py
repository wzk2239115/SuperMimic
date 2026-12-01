"""Compare the chosen Q1 floor policy with a live handoff to its original teachers."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"


def teacher_paths(run: Path, overrides: argparse.Namespace) -> tuple[Path, Path, Path]:
  micro, deep, starts = (
    overrides.micro_checkpoint,
    overrides.deep_checkpoint,
    overrides.deep_starts,
  )
  if micro is None or deep is None:
    reports = (run / "teacher-replay.json", run / "teacher-auto.json")
    records = (json.loads(p.read_text()) for p in reports if p.is_file())
    source = next((r for r in records if r["stand_passed"] > 0), None)
    if source is None:
      raise ValueError(
        "Supply --micro-checkpoint and --deep-checkpoint for a run without teacher reports"
      )
    micro = micro or Path(source["checkpoint"])
    deep = (
      deep
      or Path(source["source_candidate"]).parents[1] / "deep/deep_support_policy.pt"
    )
  if starts is None:
    starts = Path(json.loads((deep.parent / "eval.json").read_text())["reference_bank"])
  return micro.resolve(), deep.resolve(), starts.resolve()


def compare_reports(baseline: dict, hybrid: dict, horizon: int) -> dict:
  if any(
    baseline[k] != hybrid[k]
    for k in ("checkpoint", "update", "heldout_sha256", "training_sha256")
  ):
    raise ValueError(
      "Paired diagnostic requires the same checkpoint and physical start bank"
    )
  if any(r["episode_steps"] != horizon for r in (baseline, hybrid)):
    raise ValueError("Unexpected hybrid horizon")

  def episodes(report: dict) -> dict:
    rows = {row["start_index"]: row for row in report["episodes"]}
    if not len(rows) == len(report["episodes"]) == report["evaluated_starts"]:
      raise ValueError("Duplicate or missing diagnostic trials")
    return rows

  a, b = episodes(baseline), episodes(hybrid)
  if a.keys() != b.keys() or not a:
    raise ValueError("Both controllers must run the same nonempty set of starts")
  outcomes = dict(
    both_stood=0, only_baseline_stood=0, only_handoff_stood=0, neither_stood=0
  )
  for index, old in a.items():
    new = b[index]
    if (
      old["pose_class"] != new["pose_class"]
      or max(old["evaluated_steps"], new["evaluated_steps"]) > horizon
    ):
      raise ValueError("Invalid pose labels or step budget for paired trial")
    won_a, won_b = old["stand_passed"], new["stand_passed"]
    prefix_metrics = (
      "evaluated_steps",
      "first_bilateral_support_step",
      "first_supported_lift_step",
      "longest_strict_stand_steps",
      "stand_passed",
      "peak_pelvis_height_m",
    )
    if new["first_support_handoff_step"] is None and any(
      old[k] != new[k] for k in prefix_metrics
    ):
      raise ValueError(f"Policies without a handoff disagreed at start {index}")
    if won_a and won_b:
      outcomes["both_stood"] += 1
    elif won_a:
      outcomes["only_baseline_stood"] += 1
    elif won_b:
      outcomes["only_handoff_stood"] += 1
    else:
      outcomes["neither_stood"] += 1
  row_values = list(b.values())
  missed = [r for r in row_values if r["first_support_handoff_step"] is None]
  blockers = Counter()
  for row in missed:
    blockers.update(row["gate_failure_steps"])
  return {
    "checkpoint_update": baseline["update"],
    "fresh_starts": len(a),
    "baseline_supported": sum(
      r["first_bilateral_support_step"] is not None for r in a.values()
    ),
    "baseline_lifted": sum(
      r["first_supported_lift_step"] is not None for r in a.values()
    ),
    "baseline_stood": baseline["stand_passed"],
    "handoff_triggered": sum(
      r["first_support_handoff_step"] is not None for r in row_values
    ),
    "teacher_lift_completed": sum(
      r["first_micro_lift_step"] is not None for r in row_values
    ),
    "hybrid_stood": hybrid["stand_passed"],
    "paired_standing": outcomes,
    "missed_handoff": {
      "starts": len(missed),
      "loaded_bilateral_ticks": sum(r["loaded_bilateral_prefix_steps"] for r in missed),
      "longest_ready_streak_ticks": max(
        (r["longest_basin_steps"] for r in missed), default=0
      ),
      "failed_checks_on_loaded_ticks": dict(blockers),
    },
  }


def original_policies(
  source: Path, args: argparse.Namespace
) -> tuple[Path, Path, Path, Path, Path, int]:
  from supermimic.recovery_deep_distill import digest
  from supermimic.recovery_train import checkpoint_on
  from supermimic.robot import Q1Robot

  chosen = json.loads((source / "test.json").read_text())
  checkpoint = source / "learner" / f"recovery_{int(chosen['update'])}.pt"
  payload = checkpoint_on(checkpoint, Q1Robot(XML), "cpu")
  if payload["update"] != chosen["update"] or payload["goal"] != "floor_recovery":
    raise ValueError("Expected the selected floor-recovery checkpoint")
  micro, deep, refs = teacher_paths(source, args)
  demo = Path(json.loads((source / "learner/config.json").read_text())["demonstration"])
  if (source / "demonstration.npz").is_file():
    demo = source / "demonstration.npz"
  if payload["demonstration_sha256"] != digest(demo):
    raise ValueError("Floor checkpoint and exported teacher demonstration do not match")
  with np.load(demo, allow_pickle=False) as data:
    if (
      digest(micro) != data["micro_checkpoint_sha256"].item()
      or digest(deep) != data["deep_checkpoint_sha256"].item()
    ):
      raise ValueError(
        "Use the micro and standing teachers that produced the training demonstration"
      )
  return checkpoint, demo, micro, deep, refs, int(payload["episode_steps"])


def run(args: argparse.Namespace) -> None:
  from generate_q1_random_falls import generate
  from report_q1_floor_run import summarize_run

  from supermimic.recovery_fall_eval import pose_keys

  source = args.run_dir.resolve()
  checkpoint, _, micro, deep, refs, horizon = original_policies(source, args)
  work = Path(tempfile.mkdtemp(prefix="handoff-check-", dir=source))
  print(f"诊断目录 {work}", flush=True)
  original = summarize_run(source)
  (work / "original-run.json").write_text(
    json.dumps(original, ensure_ascii=False, indent=2) + "\n"
  )
  fresh = work / "development.npz"
  generate(XML, fresh, 2, args.seed, 3000)
  fresh_keys = set(pose_keys(fresh))
  for split in ("train.npz", "validation.npz", "test.npz"):
    if fresh_keys.intersection(pose_keys(source / split)):
      raise ValueError(f"Development poses overlap with {split}; choose a fresh seed")
  common = [
    "--robot-xml",
    str(XML),
    "--starts",
    str(fresh),
    "--train-starts",
    str(source / "train.npz"),
    "--checkpoint",
    str(checkpoint),
    "--workers",
    str(args.workers),
  ]
  commands = {
    "baseline": ["supermimic.recovery_fall_eval", *common],
    "hybrid": [
      "supermimic.recovery_floor_handoff",
      *common,
      "--micro-checkpoint",
      str(micro),
      "--deep-checkpoint",
      str(deep),
      "--deep-starts",
      str(refs),
    ],
  }

  def evaluate(name: str) -> None:
    with (work / f"{name}.log").open("w") as stream:
      result = subprocess.run(
        [
          sys.executable,
          "-u",
          "-m",
          *commands[name],
          "--trace-dir",
          str(work / f"{name}-traces"),
          "--output",
          str(work / f"{name}.json"),
        ],
        stdout=stream,
        stderr=subprocess.STDOUT,
      )
    if result.returncode:
      raise RuntimeError(f"{name}: {(work / f'{name}.log').read_text()[-3000:]}")

  with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(evaluate, commands))
  baseline, hybrid = (
    json.loads((work / f"{name}.json").read_text()) for name in commands
  )
  summary = compare_reports(baseline, hybrid, horizon)
  summary["hybrid_failures"] = dict(
    Counter(r["failure"] for r in hybrid["episodes"] if not r["stand_passed"])
  )
  summary["handoff_by_pose"] = {}
  for row in hybrid["episodes"]:
    counts = summary["handoff_by_pose"].setdefault(
      row["pose_class"], dict(starts=0, triggered=0, lifted=0, stood=0)
    )
    counts["starts"] += 1
    counts["triggered"] += int(row["first_support_handoff_step"] is not None)
    counts["lifted"] += int(row["first_micro_lift_step"] is not None)
    counts["stood"] += int(row["stand_passed"])
  (work / "summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
  )
  print(json.dumps(summary, ensure_ascii=False), flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--micro-checkpoint", type=Path)
  parser.add_argument("--deep-checkpoint", type=Path)
  parser.add_argument("--deep-starts", type=Path)
  parser.add_argument("--seed", type=int, default=31009)
  parser.add_argument(
    "--workers", type=int, default=6, help="CPU workers per controller"
  )
  args = parser.parse_args()
  if args.workers < 1 or args.seed < 0:
    parser.error("Use a positive worker count and nonnegative seed")
  sys.path.insert(0, str(ROOT / "src"))
  os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
  )
  os.environ["OMP_NUM_THREADS"] = "1"
  os.environ["CUDA_VISIBLE_DEVICES"] = ""
  run(args)


if __name__ == "__main__":
  main()
