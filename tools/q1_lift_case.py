"""Collect the simulation inputs needed to reproduce one measured Q1 lift failure."""

import json
import shutil
from pathlib import Path

import numpy as np
from diagnose_q1_floor_handoff import XML, original_policies
from probe_q1_floor_teacher import ProbeConfig, read_prefixes
from run_q1_lift_followup import archived_prefix

from supermimic.recovery_deep_distill import digest
from supermimic.robot import Q1Robot


def load_case(directory: Path, out: Path):
  data = json.loads((directory / "case.json").read_text())
  for name, checksum in data["sha256"].items():
    if Path(name).name != name or digest(directory / name) != checksum:
      raise ValueError(f"Replay case file or checksum mismatch: {name}")
  cfg = ProbeConfig(
    XML,
    directory / "starts.npz",
    directory / "demo.npz",
    directory / "micro.pt",
    directory / "deep-starts.npz",
    directory / "deep.pt",
    out,
  )
  row = data["frozen"]
  with np.load(cfg.starts, allow_pickle=False) as starts:
    count = len(starts["qpos"])
    if str(starts["start_kind"][row["start_index"]]) != row["start_kind"]:
      raise ValueError("Start index differs from stored physical pose")
  candidates = read_prefixes(
    directory / "candidate.npz",
    data["sha256"]["starts.npz"],
    Q1Robot(XML).asset_sha256,
    data["sha256"]["demo.npz"],
    count,
  )
  (prefix,) = [
    p
    for i, p in candidates
    if i == row["start_index"] and p.row == row["candidate_row"] and p.arm == row["arm"]
  ]
  if len(prefix.actions) != row["prefix_length"]:
    raise ValueError("Stored floor action sequence changed length")
  return cfg, data, prefix


def export_case(args, directory: Path):
  replay = args.replay_dir.resolve()
  search, source = replay.parent, replay.parent.parent
  summary = json.loads((replay / "summary.json").read_text())
  full = json.loads((replay / "replays.json").read_text())
  verified = json.loads((search / "verified.json").read_text())
  if digest(search / "verified.json") != summary["source_verified_sha256"]:
    raise ValueError("Previous lift comparison and floor prefixes do not match")
  if (
    verified["support_handoff_dwell_steps"],
    verified["required_capture_margin_m"],
    verified["required_stand_steps"],
    verified["episode_horizon"],
  ) != (10, 0.005, 100, 1800):
    raise ValueError("Unexpected source physics gates")
  candidates = [
    c
    for c in full["cases"]
    if c["baseline"]["start_index"] == args.start_index
    and c["baseline"]["arm"] == "target_tracking"
  ]
  if len(candidates) != 1:
    raise ValueError(
      f"Expected one evaluated target-tracking prefix for start {args.start_index}"
    )
  case = candidates[0]
  row = case["baseline"]
  exact = full["reference"]
  if (
    row["first_support_handoff_step"] is None
    or row["first_micro_lift_step"] is not None
    or not exact["stand_passed"]
  ):
    raise ValueError(
      "Expected a failed lift after live support and the successful source control"
    )
  _, demo, micro, deep, refs, _ = original_policies(source, args)
  files = {
    "starts.npz": search / "starts.npz",
    "demo.npz": demo,
    "micro.pt": micro,
    "deep-starts.npz": refs,
    "deep.pt": deep,
    "candidate.npz": Path(row["candidate_file"]),
  }
  for name, key in (
    ("starts.npz", "starts_sha256"),
    ("demo.npz", "demonstration_sha256"),
    ("micro.pt", "micro_checkpoint_sha256"),
    ("deep-starts.npz", "deep_starts_sha256"),
    ("deep.pt", "deep_checkpoint_sha256"),
  ):
    if digest(files[name]) != verified[key]:
      raise ValueError(f"Incorrect source {name}")
  if (
    digest(files["candidate.npz"]) != verified["candidate_files"][row["candidate_file"]]
  ):
    raise ValueError("The original floor candidate has changed")
  # Pose keys alone need only qpos. Keep exclusions portable without unrelated learner files.
  exclude = [source / n for n in ("train.npz", "validation.npz", "test.npz")]
  exclude += list(source.glob("handoff-check-*/development.npz")) + list(
    source.glob("support-8gpu-*/probe.npz")
  )
  exclude += list(source.glob("prefix-search-*/starts.npz"))
  directory.mkdir()
  with (directory / "excluded.npz").open("xb") as f:
    poses = []
    for path in exclude:
      with np.load(path, allow_pickle=False) as bank:
        poses.append(bank["qpos"])
    np.savez_compressed(f, qpos=np.concatenate(poses))
  for name, path in files.items():
    shutil.copyfile(path, directory / name)

  def measurements(entry):
    return {
      k: v
      for k, v in entry.items()
      if k not in ("pose_trace", "trace", "candidate_file")
    }

  slow = next(
    r for r in case["variants"] if r["micro_variant"] == "track_absolute_slow"
  )
  data = {
    "frozen": measurements(row),
    "slow": measurements(slow),
    "reference": measurements(exact),
    "source_verified_sha256": summary["source_verified_sha256"],
    "source_replays_sha256": digest(replay / "replays.json"),
    "sha256": {name: digest(directory / name) for name in (*files, "excluded.npz")},
  }
  (directory / "case.json").write_text(
    json.dumps(data, indent=2, allow_nan=False) + "\n"
  )


def exact_prefix(cfg, data):
  return archived_prefix(data["reference"], cfg, {})
