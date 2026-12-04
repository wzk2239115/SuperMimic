"""Run end-to-end clean recovery PPO and paired native MuJoCo evaluations."""

import argparse
import json
import math
import multiprocessing as mp
import os
import signal
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from search_q1_clean_8gpu import (
  FLOOR_CLASSES,
  FRICTIONS,
  HOLD,
  PHYSICS_STEPS,
  XML,
  CleanFloorEnv,
  NativeConfig,
  digest,
  generate_bank,
  intersect_conditions,
  native_rows,
  paired,
  pose_keys,
  read,
  save_json,
)

from supermimic.recovery_clean import NativeCleanPolicy
from supermimic.recovery_deep_teacher import STAND_STEPS
from supermimic.recovery_fall_eval import evaluate_rows
from supermimic.recovery_starts import RecoveryAssetMismatch


def policy_rows(cfg, indices, examples):
  return evaluate_rows(
    cfg,
    indices,
    examples,
    lambda c, e, m, meter: partial(NativeCleanPolicy, e, m),
    env_class=partial(
      CleanFloorEnv, physics_timestep=cfg.physics_timestep, friction=cfg.friction
    ),
  )


def checked_native_rows(cfg, indices):
  evaluate = native_rows if cfg.settings is not None else policy_rows
  try:
    return evaluate(cfg, indices, set())
  except RecoveryAssetMismatch:
    # Re-load the native model once. Both attempts must pass the original
    # fingerprint check before simulating even the first pose.
    print(f"重新读取仿真模型并核对资产指纹：{cfg.starts}", flush=True)
    return evaluate(cfg, indices, set())


def fixed_banks(work, source_run, source, counts):
  seen = set(pose_keys(Path(source["train"])))
  for root in (source_run, Path(source["source"]), Path(source["source"]).parent):
    for name in ("validation.npz", "test.npz"):
      if (root / name).exists():
        seen.update(pose_keys(root / name))
  banks = {}
  for split, n, seed in zip(
    ("development", "test"), counts, (83177263, 83189271), strict=True
  ):
    bank = work / f"{split}.npz"
    if not bank.exists():
      print(f"正在生成 {bank.name}，共 {6 * n} 个固定姿态。", flush=True)
      generate_bank(XML, bank, n, seed, progress=True)
    keys = pose_keys(bank)
    with np.load(bank, allow_pickle=False) as data:
      if Counter(data["pose_class"].tolist()) != dict.fromkeys(FLOOR_CLASSES, n):
        raise ValueError(f"Wrong class counts in {bank}")
    if len(set(keys)) != len(keys) or seen.intersection(keys):
      raise ValueError(f"Duplicate or overlapping {split} poses")
    seen.update(keys)
    banks[split] = digest(bank)
  return banks


def assess(work, split, label, checkpoint, settings, recipe, pool, workers):
  bank = work / f"{split}.npz"
  if digest(bank) != recipe["banks"][split]:
    raise ValueError(f"Fixed evaluation bank changed: {bank}")
  identity = dict(
    checkpoint_sha256=digest(checkpoint),
    heldout_sha256=recipe["banks"][split],
    settings=settings,
    training_sha256=recipe["train_sha256"],
  )
  path = work / f"{split}-{label}.json"
  if path.exists():
    saved = read(path)
    if any(saved[k] != v for k, v in identity.items()):
      raise ValueError(f"Incompatible cached evaluation {path}")
    return saved
  with np.load(bank, allow_pickle=False) as data:
    n = len(data["pose_class"])
  indices = list(range(n))
  cfg = NativeConfig(
    XML, bank, checkpoint, path, required_stand_steps=HOLD, settings=settings
  )
  splits = min(n, max(1, math.ceil(workers / 6)))
  jobs = {}
  for dt in PHYSICS_STEPS:
    for mu in FRICTIONS:
      condition = replace(cfg, physics_timestep=dt, friction=mu)
      jobs[dt, mu] = [
        pool.submit(checked_native_rows, condition, indices[i::splits])
        for i in range(splits)
      ]
  conditions = []
  for (dt, mu), tasks in jobs.items():
    rows = sorted(
      (r for task in tasks for r in task.result()), key=lambda r: r["start_index"]
    )
    if [r["start_index"] for r in rows] != indices:
      raise ValueError("Incomplete native evaluation")
    conditions.append(
      dict(
        **identity,
        episodes=rows,
        per_pose_class=FLOOR_CLASSES,
        physics_timestep_s=dt,
        floor_friction=mu,
        stand_passed=sum(r["stand_passed"] for r in rows),
      )
    )
  result = intersect_conditions(conditions)
  result.update(
    evaluated_starts=n,
    checkpoint=str(checkpoint),
    controller=label,
    required_stand_steps=HOLD,
    start_bank=str(bank),
    checked_pose_overlap=True,
    failure_counts_by_domain=[
      dict(
        dt=r["physics_timestep_s"],
        friction=r["floor_friction"],
        failures=dict(
          Counter(e["failure"] for e in r["episodes"] if not e["stand_passed"])
        ),
      )
      for r in conditions
    ],
  )
  save_json(path, result)
  print(
    f"{split} {label}  六种条件全部干净站稳 {result['stand_passed']}/{n}", flush=True
  )
  return result


def snapshots(work):
  return sorted(
    work.glob("attempt-*/learner/recovery_*.pt"),
    key=lambda p: int(p.stem.split("_")[1]),
  )


def comparison(before, after):
  delta = paired(before, after)
  old, new = delta["overall"]
  total = delta["total"]
  return dict(
    **delta,
    before_rate=old / total,
    after_rate=new / total,
    percentage_point_change=100 * (new - old) / total,
    gained=sum(c["gained"] for c in delta["per_pose"].values()),
    lost=sum(c["lost"] for c in delta["per_pose"].values()),
  )


def learner(args, recipe, previous):
  parent = Path(recipe["checkpoint"])
  original = torch.load(parent, map_location="cpu", weights_only=True)
  if (
    original.get("goal") != "floor_recovery"
    or original["starts_sha256"] != recipe["train_sha256"]
  ):
    raise ValueError("Expected the floor policy and its original training bank")
  used = 0
  if previous:
    saved = torch.load(previous, map_location="cpu", weights_only=True)
    if saved.get("clean_parent_sha256") != recipe["checkpoint_sha256"]:
      raise ValueError("Resume checkpoint belongs to a different parent")
    used = saved["training_seconds"]
  remaining = math.ceil(args.hours * 3600 - used)
  if remaining <= 0:
    return None
  attempt = Path(mkdtemp(prefix="attempt-", dir=args.run_dir))
  command = [
    sys.executable,
    "-u",
    "-m",
    "torch.distributed.run",
    "--rdzv-backend=c10d",
    "--rdzv-endpoint=127.0.0.1:0",
    "--local-addr=127.0.0.1",
    "--nproc-per-node",
    str(args.ranks),
    "-m",
    "supermimic.recovery_train",
    "--robot-xml",
    str(XML),
    "--starts",
    recipe["train"],
    "--output-dir",
    str(attempt / "learner"),
    "--goal",
    "clean_recovery",
    "--clean-parent",
    str(parent),
    "--device",
    args.device,
    "--hidden",
    str(original["hidden"]),
    "--num-envs",
    str(args.num_envs),
    "--epochs",
    "2",
    "--minibatches",
    "8",
    "--rollout-steps",
    "32",
    "--learning-rate",
    "0.00003",
    "--cpu-threads",
    "1",
    "--stand-steps",
    str(HOLD),
    "--episode-steps",
    str(original["episode_steps"] + HOLD - STAND_STEPS),
    "--updates",
    "100000000",
    "--save-interval",
    "100000000",
    "--save-seconds",
    "3600",
    "--max-wall-seconds",
    str(remaining),
    "--seed",
    "738412",
  ]
  if previous:
    command.extend(["--resume", str(previous)])
  with (attempt / "learner.log").open("ab") as log:
    process = subprocess.Popen(
      command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
  print(
    f"已启动 torchrun PID {process.pid}，配置 {args.ranks} 个 {args.device} 进程，"
    f"训练预算剩余 {remaining} 秒。训练日志 {attempt / 'learner.log'}",
    flush=True,
  )
  return process


def campaign(args):
  work = args.run_dir.resolve()
  work.mkdir(parents=True, exist_ok=True)
  args.run_dir = work
  source = read(args.source_run / "recipe.json")
  print("正在核对起始 checkpoint 和训练姿态库。", flush=True)
  parent, train = Path(source["checkpoint"]), Path(source["train"])
  if (
    digest(parent) != source["checkpoint_sha256"]
    or digest(train) != source["train_sha256"]
  ):
    raise ValueError("Parent artifacts differ from the archived robust run")
  selected = args.source_run / "selected-controller.json"
  if selected.exists():
    incumbent = read(selected)
    if Path(incumbent["checkpoint"]).resolve() != parent.resolve():
      raise ValueError("Selected controller has a different actor")
    settings = incumbent["settings"]
    settings_source = str(selected.resolve())
  else:
    settings = source["base"]
    settings_source = str((args.source_run / "recipe.json").resolve())
  recipe = dict(
    checkpoint=str(parent),
    checkpoint_sha256=source["checkpoint_sha256"],
    train=str(train),
    train_sha256=source["train_sha256"],
    incumbent=settings,
    incumbent_source=settings_source,
    ranks=args.ranks,
    num_envs=args.num_envs,
    hours=args.hours,
    device=args.device,
  )
  manifest = work / "recipe.json"
  prior = read(manifest) if manifest.exists() else None
  if prior is not None and {k: v for k, v in prior.items() if k != "banks"} != recipe:
    raise ValueError("Run directory already contains a different experiment")
  if prior is None:
    save_json(manifest, recipe)
  final = work / "paired-clean-test.json"
  saved = snapshots(work)
  process = None
  if not final.exists():
    process = learner(args, recipe, saved[-1] if saved else None)
  try:
    # The learner reads only the archived train bank. CPU preparation of held-out
    # poses can run independently, before native scoring starts.
    banks = fixed_banks(
      work, args.source_run, source, (args.dev_per_class, args.test_per_class)
    )
    if prior is not None and "banks" in prior and prior["banks"] != banks:
      raise ValueError("The fixed evaluation bank differs from the original experiment")
    recipe["banks"] = banks
    save_json(manifest, recipe)
    if final.exists():
      print(final, flush=True)
      return
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
      evaluate = partial(assess, work, recipe=recipe, pool=pool, workers=args.workers)
      base = evaluate("development", "parent-policy", parent, None)
      incumbent_dev = evaluate("development", "previous-controller", parent, settings)
      candidates = {}

      def collect():
        for checkpoint in snapshots(work):
          if checkpoint not in candidates:
            result = evaluate("development", checkpoint.stem, checkpoint, None)
            candidates[checkpoint] = result
            print(
              f"固定姿态对照 {checkpoint.stem}",
              json.dumps(comparison(base, result)),
              flush=True,
            )
            save_json(
              work / "progress.json",
              dict(
                parent=base["stand_passed"],
                previous_controller=incumbent_dev["stand_passed"],
                starts=base["evaluated_starts"],
                heldout_sha256=banks["development"],
                checkpoints=[
                  dict(checkpoint=str(p), **comparison(base, r))
                  for p, r in candidates.items()
                ],
              ),
            )

      while process is not None and process.poll() is None:
        collect()
        try:
          process.wait(timeout=10)
        except subprocess.TimeoutExpired:
          pass
      if process is not None and process.returncode:
        raise RuntimeError(
          f"PPO exited with {process.returncode}; see attempt-*/learner.log"
        )
      collect()
      if not candidates:
        raise RuntimeError("PPO did not publish a trained checkpoint")
      last = torch.load(snapshots(work)[-1], map_location="cpu", weights_only=True)
      if last["training_seconds"] < args.hours * 3600:
        raise RuntimeError(
          "PPO stopped early. Re-run the launcher to resume its remaining training budget."
        )

      def merit(p):
        r = candidates[p]
        return (
          r["stand_passed"],
          min(x["stand_passed"] for x in r["per_pose_class"].values()),
          sum(e["longest_strict_stand_steps"] for e in r["episodes"]),
        )

      best = max(candidates, key=merit)
      save_json(
        work / "selected-policy.json",
        dict(
          checkpoint=str(best),
          checkpoint_sha256=digest(best),
          development_bank_sha256=banks["development"],
          development_passed=candidates[best]["stand_passed"],
        ),
      )
      before = evaluate("test", "parent-policy", parent, None)
      old = evaluate("test", "previous-controller", parent, settings)
      after = evaluate("test", best.stem, best, None)
      report = dict(
        checkpoint=str(best),
        checkpoint_sha256=digest(best),
        test_sha256=banks["test"],
        training_seconds=last["training_seconds"],
        vs_parent_policy=comparison(before, after),
        vs_previous_controller=comparison(old, after),
      )
      save_json(final, report)
      for name, key in (
        ("原神经策略", "vs_parent_policy"),
        ("上一版控制器", "vs_previous_controller"),
      ):
        diff = report[key]
        print(
          f"独立测试，相对{name} {diff['before_rate']:.1%} → {diff['after_rate']:.1%}，"
          f"改善 {diff['gained']} 个、退步 {diff['lost']} 个，共 {diff['total']} 个固定姿态",
          flush=True,
        )
      print(final, flush=True)
  finally:
    if process is not None and process.poll() is None:
      os.killpg(process.pid, signal.SIGTERM)
      try:
        process.wait(timeout=30)
      except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--source-run", type=Path, required=True)
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--hours", type=float, default=8)
  p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  p.add_argument("--ranks", type=int, default=8)
  p.add_argument("--num-envs", type=int, default=16384)
  p.add_argument("--workers", type=int, default=18)
  p.add_argument("--dev-per-class", type=int, default=4)
  p.add_argument("--test-per-class", type=int, default=32)
  args = p.parse_args()
  if (
    min(
      args.ranks, args.num_envs, args.workers, args.dev_per_class, args.test_per_class
    )
    < 1
    or not math.isfinite(args.hours)
    or args.hours <= 0
    or args.num_envs % args.ranks
  ):
    p.error("Invalid budget, rank or sample counts")
  if args.device == "cuda" and (args.ranks != 8 or torch.cuda.device_count() < 8):
    p.error("This CUDA campaign needs eight visible GPUs")
  campaign(args)
