"""Summarize a completed Q1 floor run from its existing logs and replay traces."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np


def milestones(episodes: list[dict]) -> dict:
  return {
    "starts": len(episodes),
    "supported_5_steps": sum(
      e["first_bilateral_support_step"] is not None for e in episodes
    ),
    "lifted_5_steps": sum(e["first_supported_lift_step"] is not None for e in episodes),
    "stood_100_steps": sum(e["stand_passed"] for e in episodes),
  }


def training_by_start(path: Path, selected: int) -> dict:
  completed, won = Counter(), Counter()
  last_update = 0
  with path.open() as stream:
    for line in stream:
      row = json.loads(line)
      last_update = row["update"]
      if last_update > selected:
        break
      for label, counts in row["per_pose_class"].items():
        completed[label] += counts["episodes"]
        won[label] += counts["successful"]
  if last_update < selected:
    raise ValueError(f"Training log ends before chosen update {selected}: {path}")
  return {
    label: {"episodes": completed[label], "stood": won[label]}
    for label in sorted(completed)
  }


def token_windows(run: Path, episodes: list[dict]) -> dict:
  # Only a subset of failed trials was saved. Keep its denominators explicit.
  windows = {
    key: {"traces": 0, "ticks": Counter()}
    for key in ("first_second", "second_after_support_confirmation")
  }
  for e in episodes:
    if "trace" not in e:
      continue
    recorded = Path(e["trace"])
    local = run / "test-traces" / recorded.name
    path = local if local.is_file() else recorded
    if not path.is_file():
      continue
    with np.load(path, allow_pickle=False) as trace:
      if (
        int(trace["start_index"]) != e["start_index"]
        or str(trace["pose_class"]) != e["pose_class"]
      ):
        raise ValueError(f"Trace does not match evaluated start: {path}")
      if float(trace["fps"]) != 50:
        raise ValueError(f"Expected a 50 Hz recovery trace: {path}")
      ids = trace["token_ids"]
      names = trace["token_names"]
      if len(ids) != e["evaluated_steps"]:
        raise ValueError(f"Trace length does not match evaluated action count: {path}")
      at = e["first_bilateral_support_step"]
      # Steps in the report are one-based. If steps s through s+4 qualify,
      # action index s+4 is the first decision after confirmation.
      for key, start in (
        ("first_second", 0),
        ("second_after_support_confirmation", at + 4 if at is not None else None),
      ):
        if start is not None and start < len(ids):
          window = windows[key]
          window["traces"] += 1
          window["ticks"].update(names[ids[start : start + 50]].tolist())
  return windows


def summarize_run(run: Path) -> dict:
  run = Path(run)
  test = json.loads((run / "test.json").read_text())
  episodes = test["episodes"]
  if len(episodes) != test["evaluated_starts"] or not episodes:
    raise ValueError("Expected full test.json with one detail row per evaluated start")
  selected = test["update"]
  by_pose = {}
  for label in sorted({e["pose_class"] for e in episodes}):
    rows = [e for e in episodes if e["pose_class"] == label]
    observed = [
      e["first_bilateral_support_step"]
      for e in rows
      if e["first_bilateral_support_step"] is not None
    ]
    ticks = Counter()
    for row in rows:
      ticks.update(row["token_steps"])
    by_pose[label] = {
      **milestones(rows),
      "median_first_support_s_if_reached": median(observed) / 50 if observed else None,
      "median_peak_pelvis_m": round(median(e["peak_pelvis_height_m"] for e in rows), 3),
      "token_ticks": ticks,
      "median_token_switches": median(e["token_switches"] for e in rows),
    }
  validation = {}
  for path in sorted((run / "validation").glob("*.json")):
    report = json.loads(path.read_text())
    validation[report["update"]] = milestones(report["episodes"])
  summary = {
    "selected_update": selected,
    "test": milestones(episodes),
    "test_by_pose": by_pose,
    "test_recorded_token_windows": token_windows(run, episodes),
    "validation_by_update": dict(sorted(validation.items())),
    "completed_training_episodes_through_selected_update": training_by_start(
      run / "learner/metrics.jsonl", selected
    ),
  }
  demo = run / "demonstration.npz"
  if not demo.is_file():
    config = json.loads((run / "learner/config.json").read_text())
    if config.get("demonstration"):
      demo = Path(config["demonstration"])
  if demo.is_file():
    with np.load(demo, allow_pickle=False) as data:
      summary["teacher_demo"] = {
        "stand_passed": bool(data["stand_passed"]),
        "source_start_index": int(data["source_start_index"]),
        "ticks_by_phase": dict(Counter(data["pose_class"].tolist())),
        "handoff_mode": str(data["handoff_mode"]),
      }
  return summary


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run-dir", type=Path, required=True)
  args = parser.parse_args()
  print(json.dumps(summarize_run(args.run_dir), allow_nan=False), flush=True)


if __name__ == "__main__":
  main()
