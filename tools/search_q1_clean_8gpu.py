"""Fit a smooth floor-to-stand controller in eight persistent batched physics workers."""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from zipfile import ZipFile

from run_q1_floor_8gpu import ROOT, XML

os.environ.update(MUJOCO_GL="disable", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from search_q1_side_8gpu import paired, read
from train_q1_floor_overnight import generate_bank, save_json

from supermimic.recovery_clean import (
  FAST_JOINT,
  HOLD,
  QUIET_JOINT,
  CleanFloorEnv,
  CleanMonitor,
  CleanSettings,
  CleanSettler,
  NativeCleanController,
)
from supermimic.recovery_deep_distill import digest
from supermimic.recovery_deep_teacher import STAND_STEPS
from supermimic.recovery_fall_eval import Config, evaluate_rows, pose_keys, run
from supermimic.recovery_floor import FLOOR_CLASSES
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_train import checkpoint_on, policy_from_checkpoint
from supermimic.robot import Q1Robot

SEARCH_SHARE = 0.90

BOUNDS = dict(
  height=(0.357, 0.408),
  torso_cos=(0.72, 0.96),
  dwell=(2, 22),
  ramp=(22, 150),
  load_gain=(-0.14, 0.16),
  knee_flex=(0.12, 0.46),
  response=(0.30, 1.0),
  floor_rate=(0.48, 1.0),
  entry_spin=(0.4, 5.0),
  pitch_velocity=(-0.65, 0.65),
  roll_velocity=(-0.65, 0.65),
)


def propose(rng, count, incumbent, parents):
  batch = list(dict.fromkeys([incumbent, *parents]))[: max(1, count // 3)]
  while len(batch) < count:
    local = rng.random() < 0.8
    parent = (
      parents[int(rng.integers(len(parents)))]
      if parents and rng.random() < 0.8
      else incumbent
    )
    changes = {}
    for name, (lo, hi) in BOUNDS.items():
      initial = np.clip(getattr(parent, name), lo, hi)
      value = (
        np.clip(initial + rng.normal(0, (hi - lo) * 0.13), lo, hi)
        if local
        else rng.uniform(lo, hi)
      )
      changes[name] = (
        int(round(value)) if name in ("ramp", "dwell") else round(float(value), 5)
      )
    # Keep the incumbent retry behavior; entering retry always fails clean acceptance.
    batch.append(replace(parent, **changes))
  return batch


class Worlds:
  def __init__(self, device, train, checkpoint, size):
    torch.set_num_threads(1)
    if device.startswith("cuda"):
      torch.cuda.set_device(device)
    robot = Q1Robot(XML).to(device)
    starts = RecoveryStarts.load(train, robot, device)
    payload = checkpoint_on(checkpoint, robot, device)
    self.horizon = int(payload["episode_steps"]) + HOLD - STAND_STEPS
    self.env = CleanFloorEnv(robot, starts, size, device, self.horizon, HOLD)
    self.actor = policy_from_checkpoint(payload, self.env, device)
    self.worlds = torch.arange(size, device=device)

  @torch.inference_mode()
  def score(self, settings, ids):
    env = self.env
    rows = torch.tensor(ids, device=env.device).repeat(len(settings))
    obs, _ = env.reset(self.worlds, rows)
    ctl = CleanSettler(env, [s for s in settings for _ in ids])
    monitor = CleanMonitor(ctl.first)
    streak = torch.zeros_like(rows)
    best = torch.zeros_like(rows)
    variation = torch.zeros_like(rows, dtype=torch.float32)
    duration = torch.zeros_like(rows)
    active = torch.ones_like(rows, dtype=torch.bool)
    for step in range(1, self.horizon + 1):
      before = ctl.previous
      act = ctl.action(self.actor.deterministic(obs))
      variation += active * (ctl.previous - before).square().mean(1)
      duration += active.long()
      obs, *_ = env.step(act)
      ctl.observe_warp(step)
      speed = env.simulator.qvel[:, 6:].abs().amax(-1)
      monitor.update(
        step,
        env.simulator.qpos[:, 2],
        env.support_contacts,
        speed,
        ctl.first > 0,
        ctl.retries,
        env.head_contact,
      )
      valid = active & (monitor.failure == 0)
      streak = torch.where(
        valid & (env.stand_count > 0) & (speed <= QUIET_JOINT), streak + 1, 0
      )
      best = torch.maximum(best, streak)
      active = valid & (best < HOLD)
      if step % 40 == 0 and not active.any().item():
        break
    shape = (len(settings), len(ids))
    return (
      best.reshape(shape).tolist(),
      (variation / duration.clamp_min(1)).reshape(shape).tolist(),
    )


def initialize(device, train, checkpoint, size):
  global worlds
  worlds = Worlds(device, train, checkpoint, size)


def simulate(settings, ids):
  return worlds.score(settings, ids)


def ranking(score, changes, labels):
  score, labels = np.asarray(score), np.asarray(labels)
  win = score >= HOLD
  rates = [win[labels == label].mean() for label in FLOOR_CLASSES]
  return (
    float(win.mean()),
    float(min(rates)),
    float(score.mean() / HOLD),
    -float(np.mean(changes)),
  )


def optimize(args, work, train, checkpoint, base, deadline):
  devices = [f"cuda:{i}" for i in range(8)] if args.device == "cuda" else ["cpu"]
  if args.device == "cuda" and torch.cuda.device_count() < 8:
    raise ValueError("Eight visible CUDA GPUs required")
  with np.load(train, allow_pickle=False) as bank:
    labels = bank["pose_class"]
  training = [np.flatnonzero(labels == label) for label in FLOOR_CLASSES]
  if min(map(len, training)) < args.per_class:
    raise ValueError("Training bank has too few independent falls in a pose class")
  per_gpu = args.candidates // len(devices)
  statefile = work / "search-state.json"
  state = (
    read(statefile)
    if statefile.exists()
    else dict(rounds=0, parents=[], recent=[], elapsed=0.0)
  )
  gen = state["rounds"]
  # Record completed batches atomically so a restart keeps fitted controllers and budget.
  remaining = args.hours * 3600 * SEARCH_SHARE - state["elapsed"]
  start = time.monotonic()
  cutoff = min(deadline, start + remaining)
  with ExitStack() as stack:
    pools = [
      stack.enter_context(
        ProcessPoolExecutor(
          1,
          mp_context=mp.get_context("spawn"),
          initializer=initialize,
          initargs=(device, train, checkpoint, per_gpu * 6 * args.per_class),
        )
      )
      for device in devices
    ]
    while (not args.max_rounds or gen < args.max_rounds) and (
      gen == 0 or time.monotonic() + state.get("last_seconds", 0) < cutoff
    ):
      clock = time.monotonic()
      rng = np.random.default_rng(args.seed + gen)
      ids = np.concatenate(
        [rng.choice(group, args.per_class, replace=False) for group in training]
      ).tolist()
      pop = propose(
        rng, args.candidates, base, [CleanSettings(**s) for s in state["parents"]]
      )
      jobs = [
        pool.submit(simulate, pop[i * per_gpu : (i + 1) * per_gpu], ids)
        for i, pool in enumerate(pools)
      ]
      results = [job.result() for job in jobs]
      scores = [
        ranking(length, variation, labels[ids])
        for lengths, smooth in results
        for length, variation in zip(lengths, smooth, strict=True)
      ]
      order = sorted(range(len(pop)), key=scores.__getitem__, reverse=True)
      parents = list(dict.fromkeys(pop[i] for i in order))[
        : max(2, min(8, args.candidates // 4))
      ]
      gen += 1
      duration = time.monotonic() - clock
      state.update(
        rounds=gen,
        parents=[asdict(p) for p in parents],
        recent=([asdict(parents[0])] + state["recent"])[:8],
        last_seconds=duration,
        elapsed=state["elapsed"] + duration,
      )
      save_json(statefile, state)
      print(
        f"{len(devices)} 设备搜索轮 {gen}  共 {len(pop) * len(ids)} 条轨迹  本轮干净率 {scores[order[0]][0]:.1%}  原控制器 {scores[0][0]:.1%}  用时 {duration:.0f}s",
        flush=True,
      )
      if args.max_rounds and gen >= args.max_rounds:
        break
  return list(
    dict.fromkeys(
      [CleanSettings(**s) for s in state["parents"][:3] + state["recent"][::3]]
    )
  )


@dataclass
class NativeConfig(Config):
  settings: dict | None = None


def native_rows(cfg, indices, examples):
  settings = CleanSettings(**cfg.settings)
  return evaluate_rows(
    cfg,
    indices,
    set(indices),
    lambda c, e, m, meter: partial(NativeCleanController, e, m, settings),
    env_class=CleanFloorEnv,
  )


def assess(work, name, cfg, settings, traces=False):
  path = work / (name + ".json")
  if path.exists():
    cached = read(path)
    if cached["settings"] != asdict(settings) or cached["heldout_sha256"] != digest(
      cfg.starts
    ):
      raise ValueError(f"Cached report does not match this evaluation: {path}")
    return cached
  temp = Path(mkdtemp(prefix=name + "-", dir=work))
  conf = replace(
    cfg,
    output=temp / "result.json",
    trace_dir=(temp / "traces" if traces else None),
    settings=asdict(settings),
  )
  result = run(
    conf,
    native_rows,
    experiment=dict(
      controller="clean_settler",
      settings=asdict(settings),
      sustained_joint_speed_limit_rad_s=FAST_JOINT,
      quiet_joint_speed_limit_rad_s=QUIET_JOINT,
    ),
  )
  os.replace(conf.output, path)
  return result


def prepare(work, src, train, args):
  seen = set(pose_keys(train))
  # Earlier public test results informed the design; keep them out of acceptance.
  for parent in (src, src.parent):
    for name in ("validation.npz", "test.npz"):
      if (parent / name).exists():
        seen.update(pose_keys(parent / name))
  for name, count, offset in (
    ("validation", args.validation_per_class, 11003),
    ("test", args.test_per_class, 22003),
  ):
    path = work / (name + ".npz")
    if not path.exists():
      generate_bank(XML, path, count, args.seed + offset)
    keys = pose_keys(path)
    if len(keys) != 6 * count or len(set(keys)) != len(keys) or seen.intersection(keys):
      raise ValueError(f"Size, duplicate, or overlapping poses in {name}")
    seen.update(keys)


def campaign(args):
  src = args.source_run.resolve()
  work = args.run_dir.resolve()
  archive = read(src / "test.json")
  chosen = read(src / "selected-controller.json")
  if (
    chosen["controller"] != "adaptive_settle"
    or chosen["settings"] != archive["settings"]
    or not archive["checked_pose_overlap"]
  ):
    raise ValueError("Expected the validated adaptive settling controller")
  base = CleanSettings(**chosen["settings"])
  train = Path(chosen["train_bank"])
  checkpoint = Path(chosen["checkpoint"])
  if not train.is_file():
    train = src / "train.npz"
  if not checkpoint.is_file():
    checkpoint = src / "policy.pt"
  if (
    digest(checkpoint) != archive["checkpoint_sha256"]
    or digest(train) != archive["training_sha256"]
    or digest(src / "test.npz") != archive["heldout_sha256"]
  ):
    raise ValueError("Source artifacts do not match the previous evaluation")
  recipe = dict(
    version=1,
    source=str(src),
    checkpoint=str(checkpoint),
    train=str(train),
    base=asdict(base),
    checkpoint_sha256=digest(checkpoint),
    train_sha256=digest(train),
    required_stand_steps=HOLD,
    parameters={
      k: v for k, v in vars(args).items() if k not in ("source_run", "run_dir")
    },
  )
  rec = work / "recipe.json"
  if rec.exists() and read(rec) != recipe:
    raise ValueError("Run directory has a different recipe")
  save_json(rec, recipe)
  deadline = time.monotonic() + args.hours * 3600 * SEARCH_SHARE
  prepare(work, src, train, args)
  shortlist = work / "shortlist.json"
  if not shortlist.exists():
    choices = optimize(args, work, train, checkpoint, base, deadline)
    save_json(shortlist, [asdict(s) for s in dict.fromkeys([base, *choices])])
  cfg = NativeConfig(
    XML,
    work / "validation.npz",
    checkpoint,
    work / "unused",
    train_starts=train,
    workers=args.workers,
    required_stand_steps=HOLD,
  )
  selected = work / "selected-controller.json"
  if not selected.exists():
    # GPU rankings screen candidates; native validation chooses before the test is opened.
    candidates = [CleanSettings(**s) for s in read(shortlist)]

    def merit(r):
      return r["stand_passed"], min(
        v["success_rate"] for v in r["per_pose_class"].values()
      )

    winner = base
    best = None
    for i, s in enumerate(candidates):
      result = assess(work, f"validation-{i:02d}", cfg, s)
      if best is None or merit(result) > best:
        best = merit(result)
        winner = s
    save_json(
      selected,
      dict(
        settings=asdict(winner),
        checkpoint=str(checkpoint),
        train_bank=str(train),
        controller="clean_settler",
        validation_clean_passed=best[0],
      ),
    )
  winner = CleanSettings(**read(selected)["settings"])
  cfg = replace(cfg, starts=work / "test.npz")
  reference = assess(work, "test-incumbent", cfg, base, traces=(winner == base))
  if winner == base:
    final = reference
    save_json(work / "test.json", final)
  else:
    final = assess(work, "test", cfg, winner, traces=True)
  pair = paired(reference, final)
  save_json(work / "paired-clean-test.json", pair)
  archive_path = work / "clean-traces.zip"
  with ZipFile(archive_path.with_suffix(".partial"), "w", allowZip64=True) as z:
    z.write(work / "test.json", "test.json")
    z.write(selected, selected.name)
    manifest = []
    clips = {}
    for row in final["episodes"]:
      if row["stand_passed"]:
        p = Path(row["trace"])
        member = "traces/" + p.name
        z.write(p, member)
        manifest.append(
          dict(
            start_index=row["start_index"], pose_class=row["pose_class"], trace=member
          )
        )
        if row["pose_class"] not in clips:
          with np.load(p, allow_pickle=False) as trace:
            clips[row["pose_class"]] = trace["qpos"]
    z.writestr("manifest.json", json.dumps(manifest, indent=2))
    if clips:
      from inspect_q1_stand import render

      preview = work / "clean-examples.gif"
      render(Q1Robot(XML), clips, preview)
      z.write(preview, preview.name)
  os.replace(archive_path.with_suffix(".partial"), archive_path)
  print(
    "同一批新卧姿，旧 / 新干净轨迹", pair["overall"], "/", pair["total"], flush=True
  )
  print(
    "独立报告", work / "paired-clean-test.json", "通过的轨迹", archive_path, flush=True
  )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--source-run", type=Path, required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--hours", type=float, default=8)
  p.add_argument("--workers", type=int, default=24)
  p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
  p.add_argument("--per-class", type=int, default=8)
  p.add_argument("--validation-per-class", type=int, default=12)
  p.add_argument("--test-per-class", type=int, default=32)
  p.add_argument("--candidates", type=int, default=128)
  p.add_argument("--seed", type=int, default=3197281)
  p.add_argument("--max-rounds", type=int, default=0)
  a = p.parse_args()
  if (
    not np.isfinite(a.hours)
    or min(a.hours, a.workers, a.per_class, a.validation_per_class, a.test_per_class)
    <= 0
    or a.candidates < 2
    or (a.device == "cuda" and a.candidates % 8)
    or a.max_rounds < 0
    or a.seed < 0
  ):
    p.error(
      "Use positive counts and divide the candidate population evenly across the GPUs"
    )
  a.run_dir.mkdir(parents=True, exist_ok=True)
  with (a.run_dir / "run.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    campaign(a)


if __name__ == "__main__":
  main()
