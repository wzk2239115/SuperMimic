"""Compare paired Q1 workloads across GPU widths before starting a long search."""

import argparse
import csv
import fcntl
import multiprocessing as mp
import os
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch
from search_q1_clean_8gpu import (
  FLOOR_CLASSES,
  FRICTIONS,
  HOLD,
  PHYSICS_STEPS,
  XML,
  NativeConfig,
  Worlds,
  digest,
  native_rows,
  propose,
  read,
  save_json,
  source_inputs,
)


def warm(device, train, checkpoint, width, dt, candidates, ids):
  global batch
  batch = Worlds(device, train, checkpoint, width, dt)
  batch.score(candidates, ids, friction=0.6, step_limit=4, counters=True)
  if device.startswith("cuda"):
    torch.cuda.synchronize(device)


def measure(candidates, ids, steps):
  return batch.score(candidates, ids, friction=0.6, step_limit=steps, counters=True)


@contextmanager
def telemetry(enabled):
  # External device totals include Warp allocations (outside PyTorch's allocator).
  summary = {}
  if not enabled:
    yield summary
    return
  with tempfile.TemporaryFile(mode="w+") as stream:
    process = subprocess.Popen(
      [
        "nvidia-smi",
        "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,power.draw",
        "--format=csv,noheader,nounits",
        "--loop-ms=500",
      ],
      stdout=stream,
      stderr=subprocess.DEVNULL,
    )
    try:
      yield summary
    finally:
      process.terminate()
      process.wait(timeout=10)
      stream.seek(0)
      samples = {}
      for fields in csv.reader(stream):
        if len(fields) != 6:
          continue
        index, uuid, *values = [s.strip() for s in fields]
        samples.setdefault((index, uuid), []).append(values)
      for (index, uuid), rows in samples.items():
        rec = dict(uuid=uuid, samples=len(rows))
        for i, (key, fn) in enumerate(
          (
            ("gpu_util_pct_mean", np.mean),
            ("used_mib_peak", max),
            ("total_mib", max),
            ("power_w_mean", np.mean),
          )
        ):
          vals = []
          for row in rows:
            try:
              vals.append(float(row[i]))
            except ValueError:
              pass  # Some cards do not expose board power.
          rec[key] = float(fn(vals)) if vals else None
        summary[index] = rec


def level(devices, width, train, checkpoint, candidates, ids, steps):
  repeats, rem = divmod(width, len(candidates) * len(ids))
  if rem or repeats < 1:
    raise ValueError("Benchmark widths must repeat the same physical workload exactly")
  population = candidates * repeats
  with ExitStack() as stack:
    pools = [
      stack.enter_context(ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")))
      for _ in devices
    ]
    jobs = [
      pool.submit(
        warm,
        device,
        train,
        checkpoint,
        width,
        PHYSICS_STEPS[int(i >= len(devices) / 2)],
        population,
        ids,
      )
      for i, (pool, device) in enumerate(zip(pools, devices, strict=True))
    ]
    for job in jobs:
      job.result()
    with telemetry(devices[0].startswith("cuda")) as gpu:
      begin = time.perf_counter()
      jobs = [pool.submit(measure, population, ids, steps) for pool in pools]
      rows = [job.result() for job in jobs]
      elapsed = time.perf_counter() - begin
  counts = {
    k: sum(row[k] for row in rows)
    for k in ("useful", "simulated", "after_pass", "after_fail")
  }
  if (
    counts["simulated"]
    != counts["useful"] + counts["after_pass"] + counts["after_fail"]
  ):
    raise RuntimeError("Lost world steps in benchmark accounting")
  return dict(
    status="ok",
    width=width,
    wall_seconds=elapsed,
    useful_steps_per_s=counts["useful"] / elapsed,
    unused_fraction=1 - counts["useful"] / counts["simulated"],
    counts=counts,
    ranks=rows,
    nvidia_smi=gpu,
  )


def check_native(args, src, base, checkpoint):
  # Paired diagnostic on archived poses. Long-run model selection uses separate fresh banks.
  bank = src / "test.npz"
  with np.load(bank, allow_pickle=False) as data:
    indices = [int(np.flatnonzero(data["pose_class"] == c)[0]) for c in FLOOR_CLASSES]
  output = args.run_dir / "physics-check.json"
  domains = [(dt, mu) for dt in PHYSICS_STEPS for mu in FRICTIONS]
  with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as pool:
    jobs = [
      pool.submit(
        native_rows,
        NativeConfig(
          XML,
          bank,
          checkpoint,
          output,
          required_stand_steps=HOLD,
          settings=vars(base),
          physics_timestep=dt,
          friction=mu,
        ),
        indices,
        set(),
      )
      for dt, mu in domains
    ]
    rows = [job.result() for job in jobs]
  wins = []
  results = []
  for (dt, mu), episodes in zip(domains, rows, strict=True):
    if [r["start_index"] for r in episodes] != indices:
      raise ValueError("Unpaired native diagnostic")
    passed = {r["start_index"] for r in episodes if r["stand_passed"]}
    wins.append(passed)
    results.append(dict(physics_timestep_s=dt, friction=mu, episodes=episodes))
    print(
      f"固定 PD 500 Hz，步长 {dt * 1000:g} ms，摩擦 {mu}: {len(passed)}/6", flush=True
    )
  robust = sorted(set.intersection(*wins))
  save_json(
    output,
    dict(
      source=str(src),
      checkpoint_sha256=digest(checkpoint),
      start_bank_sha256=digest(bank),
      settings=vars(base),
      control_period_s=0.02,
      pd_period_s=0.002,
      start_indices=indices,
      domains=results,
      passed_all=robust,
    ),
  )
  print(f"六种条件全部通过 {len(robust)}/6，报告 {output}", flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--source-run", required=True, type=Path)
  p.add_argument("--run-dir", required=True, type=Path)
  p.add_argument("--steps", default=320, type=int)
  p.add_argument("--cpu-smoke", action="store_true")
  args = p.parse_args()
  if args.steps < 1:
    p.error("steps must be positive")
  args.run_dir.mkdir(parents=True, exist_ok=True)
  with (args.run_dir / "bench.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base, train, checkpoint = source_inputs(args.source_run.resolve())
    if not args.cpu_smoke and torch.cuda.device_count() != 8:
      raise ValueError("Expose exactly eight CUDA GPUs for the benchmark")
    devices = ["cpu", "cpu"] if args.cpu_smoke else [f"cuda:{i}" for i in range(8)]
    widths = (6, 12, 24) if args.cpu_smoke else (768, 1536, 3072)
    rng = np.random.default_rng(3710291)
    with np.load(train, allow_pickle=False) as bank:
      labels = bank["pose_class"]
    ids = np.concatenate(
      [
        rng.choice(
          np.flatnonzero(labels == c), 1 if args.cpu_smoke else 8, replace=False
        )
        for c in FLOOR_CLASSES
      ]
    ).tolist()
    candidates = propose(rng, widths[0] // len(ids), base, [])
    recipe = dict(
      source_run=str(args.source_run.resolve()),
      steps=args.steps,
      widths=list(widths),
      devices=devices,
      device_visibility=os.environ.get("CUDA_VISIBLE_DEVICES"),
      train_sha256=digest(train),
      checkpoint_sha256=digest(checkpoint),
      base=vars(base),
      start_indices=ids,
      pd_period_s=0.002,
      physics_steps_s=list(PHYSICS_STEPS),
      friction=0.6,
    )
    path = args.run_dir / "throughput.json"
    result = read(path) if path.exists() else dict(recipe=recipe, levels=[])
    if result["recipe"] != recipe:
      raise ValueError("Benchmark directory contains a different workload")
    for width in widths[len(result["levels"]) :]:
      print(f"每卡 {width} 个环境，准备同起点同候选对照。", flush=True)
      try:
        row = level(devices, width, train, checkpoint, candidates, ids, args.steps)
      except RuntimeError as err:
        if "out of memory" not in str(err).lower():
          raise
        row = dict(status="out_of_memory", width=width, error=str(err))
      result["levels"].append(row)
      save_json(path, result)
      print(
        {k: v for k, v in row.items() if k not in ("nvidia_smi", "ranks")}, flush=True
      )
    measured = [r for r in result["levels"] if r["status"] == "ok"]
    if not measured:
      raise RuntimeError("No measured width fit in memory")
    for row in measured:
      util = [
        v["gpu_util_pct_mean"]
        for v in row["nvidia_smi"].values()
        if v["gpu_util_pct_mean"] is not None
      ]
      power = [
        v["power_w_mean"]
        for v in row["nvidia_smi"].values()
        if v["power_w_mean"] is not None
      ]
      used = [
        v["used_mib_peak"] / v["total_mib"]
        for v in row["nvidia_smi"].values()
        if v["total_mib"] and v["used_mib_peak"] is not None
      ]
      print(
        f"{row['width']} 环境/卡 | {row['useful_steps_per_s']:.0f} 有效步/秒 | 空算 {row['unused_fraction']:.1%} | "
        + (f"GPU忙碌均值 {np.mean(util):.1f}% " if util else "")
        + (f"显存占用峰值 {max(used):.1%} " if used else "")
        + (f"平均功耗 {np.mean(power):.0f} W/卡" if power else ""),
        flush=True,
      )
    best = max(measured, key=lambda r: r["useful_steps_per_s"])
    result["recommended_worlds_per_gpu"] = best["width"]
    save_json(path, result)
    print(
      f"短测最高有效吞吐 {best['useful_steps_per_s']:.0f} 步/秒，每卡 {best['width']}。完整报告 {path}",
      flush=True,
    )

    check_native(args, args.source_run.resolve(), base, checkpoint)


if __name__ == "__main__":
  main()
