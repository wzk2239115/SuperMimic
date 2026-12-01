"""Build Q1 standing demonstrations from nearby and independently sampled floor starts."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from diagnose_q1_floor_handoff import ROOT, XML, original_policies

KINDS = ("exact_reference", "perturbed_reference", "independent_training_fall")


def build_search_bank(
  neighborhood: Path, train: Path, output: Path, seed: int
) -> list[int]:
  """Preserve the original and its four neighbors; append four seeded training falls."""
  from supermimic.recovery_fall_eval import pose_keys

  meta = ("asset_sha256", "robot_name", "robot_joint_names", "root_quat_order")
  fields = ("qpos", "qvel", "joint_target_rad", "pose_class")
  base_keys = pose_keys(neighborhood)
  training_keys = pose_keys(train)
  with (
    np.load(neighborhood, allow_pickle=False) as near,
    np.load(train, allow_pickle=False) as bank,
  ):
    if len(base_keys) != 5 or len(set(base_keys)) != len(base_keys):
      raise ValueError(
        "Expected the exact reference and four distinct floor perturbations"
      )
    if any(not np.array_equal(near[k], bank[k]) for k in meta):
      raise ValueError("Training falls and demonstration belong to different robots")
    seen = set(base_keys)
    available = []
    for row in np.flatnonzero(bank["pose_class"] == "face_up"):
      if training_keys[row] not in seen:
        available.append(row)
        seen.add(training_keys[row])
    if len(available) < 4:
      raise ValueError("Need four distinct face-up poses in the original training bank")
    picked = np.random.default_rng(seed).choice(available, 4, replace=False)
    data = {k: near[k] for k in meta}
    for key in fields:
      data[key] = np.concatenate((near[key], bank[key][picked]))
    data["source_bank_row"] = np.r_[np.full(5, -1, dtype=np.int64), picked]
    data["start_kind"] = np.repeat(KINDS, [1, 4, 4])
    with output.open("xb") as stream:
      np.savez_compressed(stream, **data)
  return picked.tolist()


def summarize(rows: list[dict]) -> dict:
  """Count each physical start once, even if several of its candidates stand."""
  result = {}
  for group in KINDS[1:]:
    selected = [r for r in rows if r["start_kind"] == group]
    indices = {r["start_index"] for r in selected}
    if len(indices) != 4:
      raise ValueError(f"Expected four measured starts for {group}")
    entry = {"starts": len(indices)}
    passed = {}
    for arm in ("raw_demo", "target_tracking", "search"):
      attempts = [r for r in selected if r["arm"] == arm]
      if {r["start_index"] for r in attempts} != indices:
        raise ValueError(f"Missing CPU replay of {arm} for {group}")
      passed[arm] = {r["start_index"] for r in attempts if r["stand_passed"]}
      entry[arm] = {
        "replays": len(attempts),
        "max_cpu_ready_streak": max(r["longest_basin_steps"] for r in attempts),
        "reached_support_handoff": len(
          {
            r["start_index"]
            for r in attempts
            if r["first_support_handoff_step"] is not None
          }
        ),
        "completed_lift": len(
          {r["start_index"] for r in attempts if r["first_micro_lift_step"] is not None}
        ),
        "stood": len(passed[arm]),
      }
      if arm != "raw_demo":
        entry[arm]["search_gate_passed_cpu_gate_missed"] = sum(
          r["search_reported_ready_steps"] >= 10
          and r["first_support_handoff_step"] is None
          for r in attempts
        )
    entry["only_stood_after_search"] = sorted(
      passed["search"] - passed["raw_demo"] - passed["target_tracking"]
    )
    result[group] = entry
  return result


def run(args: argparse.Namespace) -> dict:
  import torch
  from probe_q1_floor_teacher import prepare_neighborhood, verify_prefixes
  from replay_q1_floor_demo import replay_recorded_demo

  from supermimic.recovery_deep_distill import digest
  from supermimic.recovery_train import checkpoint_on
  from supermimic.robot import Q1Robot

  torch.set_num_threads(1)
  source = args.run_dir.resolve()
  checkpoint, demo, micro, deep, refs, _ = original_policies(source, args)
  work = Path(tempfile.mkdtemp(prefix="prefix-search-", dir=source))
  print(f"仰卧轨迹搜索目录 {work}", flush=True)
  started = time.monotonic()
  nearby = work / "neighborhood.npz"
  preparation = prepare_neighborhood(XML, demo, nearby, neighbors=4, seed=args.seed)
  starts = work / "starts.npz"
  train = source / "train.npz"
  training_digest = digest(train)
  if training_digest != checkpoint_on(checkpoint, Q1Robot(XML), "cpu")["starts_sha256"]:
    raise ValueError(
      "Four independent falls must come from the source checkpoint's training bank"
    )
  picked = build_search_bank(nearby, train, starts, args.seed + 1)
  metadata = {
    "work_dir": str(work),
    "demo_sha256": digest(demo),
    "source_training_sha256": training_digest,
    "sample_seed": args.seed,
    "independent_training_bank_rows": picked,
    "neighborhood": preparation,
  }
  (work / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
  # Replay the original raw action prefix and both frozen teachers before spending 8 GPUs.
  verifier = (XML, starts, demo, micro, refs, deep)
  control = verify_prefixes(*verifier, work / "control.json", only_indices=(0,))[
    "exact_reference"
  ]
  recorded = replay_recorded_demo(XML, starts, demo)
  (work / "recorded-control.json").write_text(json.dumps(recorded, indent=2) + "\n")
  summary = {
    "work_dir": str(work),
    "exact_recorded_actions_stood": bool(recorded["stand_passed"]),
    "exact_live_handoff_stood": bool(control["stand_passed"]),
  }
  if recorded["stand_passed"] or control["stand_passed"]:
    if torch.cuda.device_count() < 8:
      raise RuntimeError(
        "Eight visible CUDA devices required for one search per physical start"
      )
    candidates = work / "candidates"
    print(f"仰卧对照已复现 {summary}。八卡各搜索一个卧姿。", flush=True)
    subprocess.run(
      [
        sys.executable,
        "-u",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        "8",
        "--module",
        "supermimic.recovery_prefix_search",
        "--robot-xml",
        str(XML),
        "--starts",
        str(starts),
        "--demo",
        str(demo),
        "--output-dir",
        str(candidates),
        "--start-indices",
        *map(str, range(1, 9)),
        "--population",
        str(args.population),
        "--generations",
        str(args.generations),
      ],
      check=True,
    )
    files = tuple(candidates / f"rank{rank}_start{rank + 1}.npz" for rank in range(8))
    for row, path in enumerate(files, 1):
      with np.load(path, allow_pickle=False) as data:
        if (
          not (data["start_indices"] == row).all()
          or data["is_nominal"].sum() != 1
          or len(data["start_indices"]) < 2
          or data["demo_sha256"].item() != metadata["demo_sha256"]
        ):
          raise ValueError(
            f"Expected nominal and searched candidates for start {row} in {path}"
          )
    report = verify_prefixes(
      *verifier,
      work / "verified.json",
      candidates=files,
      workers=args.workers,
      only_indices=tuple(range(1, 9)),
    )
    summary["status"] = "completed"
    summary["cpu_replay_by_start_kind"] = summarize(report["rows"])
    summary["verified_report"] = str(work / "verified.json")
  else:
    summary["status"] = "source_replay_failed"
    summary["control_failure"] = control["failure"]
    summary["control_report"] = str(work / "control.json")
    print("原始卧姿的连续回放未通过，保留对照记录。", flush=True)
  summary["elapsed_seconds"] = round(time.monotonic() - started, 1)
  (work / "summary.json").write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n"
  )
  print(json.dumps(summary, allow_nan=False), flush=True)
  return summary


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--seed", type=int, default=41511)
  parser.add_argument("--population", type=int, default=64)
  parser.add_argument("--generations", type=int, default=4)
  parser.add_argument("--workers", type=int, default=8)
  parser.add_argument("--micro-checkpoint", type=Path)
  parser.add_argument("--deep-checkpoint", type=Path)
  parser.add_argument("--deep-starts", type=Path)
  args = parser.parse_args()
  if args.seed < 0 or args.population < 8 or min(args.generations, args.workers) < 1:
    parser.error(
      "Use a nonnegative seed, population >= 8 and positive generations/workers"
    )
  sys.path.insert(0, str(ROOT / "src"))
  os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
  )
  os.environ["MUJOCO_GL"] = "disable"
  os.environ.pop("PYOPENGL_PLATFORM", None)
  os.environ["OMP_NUM_THREADS"] = "1"
  os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
  run(args)


if __name__ == "__main__":
  main()
