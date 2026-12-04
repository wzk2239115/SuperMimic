"""Replay saved search winners on a fixed development bank while the GPU search runs."""

import argparse
import fcntl
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from search_q1_clean_8gpu import (
  FLOOR_CLASSES,
  FRICTIONS,
  HOLD,
  PHYSICS_STEPS,
  XML,
  CleanSettings,
  NativeConfig,
  digest,
  generate_bank,
  native_rows,
  pose_keys,
  read,
  save_json,
)


def summarize(domains, labels):
  passed = set(range(len(labels)))
  failures = {"before_handoff": Counter(), "at_or_after_handoff": Counter()}
  for domain in domains:
    rows = domain["episodes"]
    if [(r["start_index"], r["pose_class"]) for r in rows] != list(enumerate(labels)):
      raise ValueError("Unpaired native episodes")
    passed.intersection_update(r["start_index"] for r in rows if r["stand_passed"])
    for r in rows:
      if not r["stand_passed"]:
        phase = "before_handoff" if r["handoff_step"] is None else "at_or_after_handoff"
        failures[phase][r["failure"]] += 1
  return dict(
    passed_indices=sorted(passed),
    passed_all=len(passed),
    starts=len(labels),
    per_pose={c: sum(labels[i] == c for i in passed) for c in FLOOR_CLASSES},
    failed_domain_episodes=failures,
  )


def compare(previous, current):
  old, new = (set(r["passed_indices"]) for r in (previous, current))
  return dict(gained=sorted(new - old), lost=sorted(old - new), both=len(old & new))


def probe(train_dir, per_class, workers):
  recipe = read(train_dir / "recipe.json")
  if not recipe["parameters"].get("robust") or recipe["required_stand_steps"] != HOLD:
    raise ValueError("Expected the six-condition clean-stand campaign")
  # One atomic read: the trainer may finish another generation during these replays.
  state = read(train_dir / "search-state.json")
  n, recent = state["rounds"], state["recent"]
  if not recent or n < len(recent):
    raise ValueError("No completed search round available")
  selections = {
    "baseline": CleanSettings(**recipe["base"]),
    f"round_{n - len(recent) + 1}": CleanSettings(**recent[-1]),
    f"round_{n}": CleanSettings(**recent[0]),
  }
  train, checkpoint = Path(recipe["train"]), Path(recipe["checkpoint"])
  if (
    digest(train) != recipe["train_sha256"]
    or digest(checkpoint) != recipe["checkpoint_sha256"]
  ):
    raise ValueError("The checkpoint or training bank differs from the search recipe")
  root = train_dir.parent / "progress-probes"
  root.mkdir(exist_ok=True)
  seed = 69308422
  bank = root / f"development-{seed}-{per_class}.npz"
  with (root / "bank.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if not bank.exists():
      generate_bank(XML, bank, per_class, seed)
  with np.load(bank, allow_pickle=False) as data:
    labels = data["pose_class"].tolist()
  keys = set(pose_keys(bank))
  if len(keys) != len(labels) or Counter(labels) != {
    c: per_class for c in FLOOR_CLASSES
  }:
    raise ValueError("Invalid fixed development bank")
  for path in (train, train_dir / "validation.npz", train_dir / "test.npz"):
    if keys.intersection(pose_keys(path)):
      raise ValueError(f"Development bank overlaps {path}")
  output = Path(mkdtemp(prefix=f"round-{n}-", dir=root))
  metadata = dict(
    round=n,
    checkpoint_sha256=recipe["checkpoint_sha256"],
    bank=str(bank),
    bank_sha256=digest(bank),
    settings={k: asdict(s) for k, s in selections.items()},
  )
  save_json(output / "snapshot.json", metadata)
  print(
    f"复验第 {n} 轮快照，固定 {len(labels)} 个姿态，6 种物理条件，CPU 报告目录 {output}",
    flush=True,
  )
  cfg = NativeConfig(
    XML, bank, checkpoint, output / "unused", required_stand_steps=HOLD
  )
  ids = list(range(len(labels)))
  results = {}
  with ProcessPoolExecutor(
    min(workers, 6 * len(set(selections.values()))), mp_context=mp.get_context("spawn")
  ) as pool:
    jobs = {
      settings: [
        (
          dt,
          mu,
          pool.submit(
            native_rows,
            replace(cfg, physics_timestep=dt, friction=mu, settings=asdict(settings)),
            ids,
            set(),
          ),
        )
        for dt in PHYSICS_STEPS
        for mu in FRICTIONS
      ]
      for settings in dict.fromkeys(selections.values())
    }
    for label, settings in selections.items():
      domains = [
        dict(physics_timestep_s=dt, friction=mu, episodes=job.result())
        for dt, mu, job in jobs[settings]
      ]
      save_json(output / f"{label}.json", domains)
      results[label] = summarize(domains, labels)
      print(label, json.dumps(results[label], ensure_ascii=False), flush=True)
  latest = results[f"round_{n}"]
  comparisons = {
    label: compare(r, latest) for label, r in results.items() if label != f"round_{n}"
  }
  save_json(
    output / "summary.json",
    dict(**metadata, results=results, paired_to_latest=comparisons),
  )
  print("与最新轮逐姿态对照", json.dumps(comparisons), flush=True)
  print(output / "summary.json", flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--run-dir", type=Path, required=True, help="Active train/ directory"
  )
  parser.add_argument("--per-class", type=int, default=2)
  parser.add_argument("--workers", type=int, default=6)
  args = parser.parse_args()
  if min(args.per_class, args.workers) < 1:
    parser.error("per-class and workers must be positive")
  probe(args.run_dir.resolve(), args.per_class, args.workers)
