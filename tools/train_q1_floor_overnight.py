"""Train one Q1 policy from a frozen recovery library on eight GPUs, with independent native evaluations."""

import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

from run_q1_floor_8gpu import (
  ROOT,
  XML,
  checkpoint_number,
  eval_command,
  rank_validation,
)


def save_json(path, value):
  with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
    json.dump(value, f, indent=2, allow_nan=False)
    f.write("\n")
  os.replace(f.name, path)


def generate_bank(xml, path, count, seed, *, progress=False):
  from generate_q1_random_falls import generate

  with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
    partial = Path(tmp) / path.name
    generate(xml, partial, count, seed, max(3000, count * 200), progress=progress)
    os.replace(partial, path)


def prepare(run, args, references):
  from prepare_q1_floor_banks import build_training_bank

  from supermimic.recovery_fall_eval import pose_keys

  shards = run / "falls"
  shards.mkdir(exist_ok=True)
  jobs = [
    (shards / f"train-{i:03}.npz", args.falls_per_class_per_shard, args.seed + i)
    for i in range(args.train_shards)
  ]
  train_files = [j[0] for j in jobs]
  jobs.extend(
    [
      (
        run / "validation.npz",
        args.validation_per_class,
        args.seed + args.train_shards,
      ),
      (run / "test.npz", args.test_per_class, args.seed + args.train_shards + 1),
    ]
  )
  pending = [j for j in jobs if not j[0].exists()]
  if pending:
    print(f"生成随机倒地姿态库，剩余 {len(pending)}/{len(jobs)} 个文件。", flush=True)
    with ProcessPoolExecutor(
      max_workers=min(args.workers, len(pending)),
      mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
      jobs = [pool.submit(generate_bank, XML, *j) for j in pending]
      for future in jobs:
        future.result()
  train = run / "train.npz"
  if not train.exists():
    keys = [key for path in train_files for key in pose_keys(path)]
    if len(keys) != len(set(keys)):
      raise ValueError("Duplicate settled training falls across shards")
    with tempfile.TemporaryDirectory(dir=run) as tmp:
      partial = Path(tmp) / train.name
      build_training_bank(
        train_files, references[0], partial, additional_demos=references[1:]
      )
      os.replace(partial, train)
  seen = set(pose_keys(train))
  for split in ("validation", "test"):
    keys = pose_keys(run / f"{split}.npz")
    if len(keys) != len(set(keys)) or seen.intersection(keys):
      raise ValueError(f"{split}: duplicate or overlapping physical poses")
    seen.update(keys)


def training_command(args, run, output, seconds, resume):
  cmd = [sys.executable, "-u", "-m"]
  if args.device == "cuda":
    cmd += [
      "torch.distributed.run",
      "--standalone",
      "--nproc-per-node",
      "8",
      "--module",
    ]
  cmd += [
    "supermimic.recovery_train",
    "--device",
    args.device,
    "--goal",
    "floor_recovery",
    "--robot-xml",
    XML,
    "--starts",
    run / "train.npz",
    "--output-dir",
    output,
    "--demonstration-library",
    args.library,
    "--randomize",
    "--num-envs",
    args.num_envs,
    "--episode-steps",
    args.episode_steps,
    "--stand-steps",
    100,
    "--rollout-steps",
    32,
    "--reverse-updates",
    600,
    "--imitation-updates",
    args.imitation_updates,
    "--hidden",
    256,
    "--epochs",
    3,
    "--minibatches",
    4,
    "--save-interval",
    96 if args.settle_run else 32,
    "--updates",
    100000000,
    "--max-wall-seconds",
    max(1, math.ceil(seconds)),
    "--cpu-threads",
    1,
    "--seed",
    args.seed,
  ]
  if args.settle_run:
    cmd += [
      "--settling-parent",
      args.parent,
      "--learning-rate",
      0.00008,
      "--fixed-action-std",
      0.12,
    ]
  if resume:
    cmd += ["--resume", resume]
  return list(map(str, cmd))


@contextmanager
def child(cmd, lock_fd, *, stdout=None):
  process = subprocess.Popen(
    cmd,
    start_new_session=True,
    pass_fds=(lock_fd,),
    stdout=stdout,
    stderr=subprocess.STDOUT if stdout else None,
  )
  try:
    yield process
  finally:
    if process.poll() is None:
      os.killpg(process.pid, signal.SIGTERM)
      try:
        process.wait(timeout=45)
      except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def latest(paths):
  return max(paths, key=checkpoint_number, default=None)


def checkpoint_seconds(path):
  import torch

  return (
    float(torch.load(path, map_location="cpu", weights_only=True)["training_seconds"])
    if path
    else 0.0
  )


def run_training(args, run, resume, remaining, lock_fd):
  """Keep validation on CPU while all GPU ranks advance the same optimizer."""
  attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=run))
  output = attempt / "learner"
  command = training_command(args, run, output, remaining, resume)
  reports = run / "validation"
  previous = latest(reports.glob("step_*.json"))
  previous_checkpoint = (
    Path(json.loads(previous.read_text())["checkpoint"]) if previous else None
  )
  last_scored = checkpoint_seconds(previous_checkpoint)
  observed = None
  scoring = None
  with ExitStack() as stack:
    learner = stack.enter_context(child(command, lock_fd))
    while True:
      try:
        status = learner.wait(timeout=10)
      except subprocess.TimeoutExpired:
        status = None
      if scoring is not None and (scoring[0].poll() is not None or status is not None):
        job, partial, report = scoring
        if job.wait() == 0:
          os.replace(partial, report)
        else:
          print("后台验证失败，训练将继续。训练结束时会复验最后的模型。", flush=True)
        scoring = None
      if status is not None:
        if status:
          raise subprocess.CalledProcessError(status, command)
        break
      path = latest(output.glob("recovery_*.pt"))
      if path is None or path == observed or scoring is not None:
        continue
      observed = path
      seconds = checkpoint_seconds(path)
      if previous is not None and seconds - last_scored < (
        900 if args.settle_run else 3600
      ):
        continue
      step = checkpoint_number(path)
      report = reports / f"step_{step}.json"
      partial = attempt / f"validation_{step}.partial"
      job = stack.enter_context(
        child(eval_command(run, path, "validation", partial, args.workers), lock_fd)
      )
      scoring = job, partial, report
      previous, last_scored = report, seconds
  result = latest(output.glob("recovery_*.pt"))
  if result is None:
    raise RuntimeError(f"No checkpoint saved in {output}")
  return result


def evaluate(
  run, path, split, report, workers, lock_fd, *, settle=False, train_bank=None
):
  # Test traces carry absolute paths in the JSON. Keep them at a stable location even on retry.
  attempt = Path(tempfile.mkdtemp(prefix=f"{split}-eval-", dir=run))
  partial = attempt / "result.json"
  cmd = eval_command(run, path, split, partial, workers)
  if settle:
    cmd[cmd.index("supermimic.recovery_fall_eval")] = "eval_q1_settling_candidate"
  if train_bank is not None:
    cmd[cmd.index("--train-starts") + 1] = str(train_bank)
  if split == "test":
    assert cmd[-2] == "--trace-dir"
    cmd[-1] = str(attempt / "traces")
  with child(cmd, lock_fd) as job:
    if job.wait():
      raise subprocess.CalledProcessError(job.returncode, cmd)
  os.replace(partial, report)


def settling_score(report):
  rows = report["episodes"]
  # A strict tick and a 99-tick hold provide distinct evidence before the first pass.
  return (
    min(r["success_rate"] for r in report["per_pose_class"].values()),
    report["stand_passed"],
    sum(row["longest_strict_stand_steps"] for row in rows),
    sum(row["first_supported_lift_step"] is not None for row in rows),
    sum(row["first_bilateral_support_step"] is not None for row in rows),
  )


def select_settling(run, args, best, lock_fd):
  directory = run / "controller-validation"
  directory.mkdir(exist_ok=True)
  options = [(best, False, run / "train.npz")]
  for name, path, settle, bank in (
    ("tuned-settle", Path(best["checkpoint"]), True, run / "train.npz"),
    ("parent", args.parent, False, args.settle_run / "train.npz"),
    ("parent-settle", args.parent, True, args.settle_run / "train.npz"),
  ):
    report = directory / f"{name}.json"
    if not report.exists():
      evaluate(
        run,
        path,
        "validation",
        report,
        args.workers,
        lock_fd,
        settle=settle,
        train_bank=bank,
      )
    options.append((json.loads(report.read_text()), settle, bank))
  winner = max(
    options,
    key=lambda opt: (
      settling_score(opt[0]),
      not opt[1],
      Path(opt[0]["checkpoint"]) == args.parent,
    ),
  )
  chosen, settle, bank = winner
  save_json(
    run / "selected-controller.json",
    {
      "checkpoint": chosen["checkpoint"],
      "controller": "policy_then_settle" if settle else "policy",
      "validation_passed": chosen["stand_passed"],
      "validation_starts": chosen["evaluated_starts"],
      "train_bank": str(bank),
    },
  )
  return winner


def render_final(run, lock_fd):
  if any(run.glob("stand-inspection-*/inspection.json")):
    return
  with child(
    [
      sys.executable,
      "-u",
      str(ROOT / "tools/inspect_q1_stand.py"),
      "--run-dir",
      str(run),
    ],
    lock_fd,
  ) as preview:
    if preview.wait():
      print(f"GIF 生成失败，完整独立评估已保存到 {run / 'test.json'}", flush=True)


def execute(args, run, lock_fd):
  from supermimic.recovery_token_actor import library_references, load_library
  from supermimic.robot import Q1Robot

  robot = Q1Robot(XML)
  load_library(args.library, robot, "cpu")
  references = [p for p, _ in library_references(args.library)]
  recipe = {
    **{
      k: (str(v) if isinstance(v, Path) else v)
      for k, v in vars(args).items()
      if v is not None
    },
    "library": str(args.library),
    "run_dir": str(run),
    "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
    "asset_sha256": robot.asset_sha256,
    "recipe_version": 1,
  }
  recipe_path = run / "recipe.json"
  if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
    raise ValueError(
      f"Arguments, library or robot changed. Use the original settings to resume {run}"
    )
  save_json(recipe_path, recipe)
  final = run / "test.json"
  if final.exists():
    if args.settle_run:
      render_final(run, lock_fd)
    print(f"训练及独立测试已完成，报告 {final}", flush=True)
    return
  if args.device == "cuda":
    import torch

    if torch.cuda.device_count() < 8 or not torch.distributed.is_nccl_available():
      raise RuntimeError("Eight visible CUDA GPUs and NCCL are required")
  print(f"本次训练目录 {run}，成功示范 {len(references)} 条。", flush=True)
  preparation_start = time.monotonic()
  training_budget = args.hours * 3600
  if args.settle_run:
    from prepare_q1_settling import prepare_settling

    from supermimic.recovery_deep_distill import digest

    previous = json.loads((args.settle_run / "test.json").read_text())
    if (
      digest(args.parent) != previous["checkpoint_sha256"]
      or digest(args.settle_run / "train.npz") != previous["training_sha256"]
    ):
      raise ValueError("Original checkpoint or training bank changed")
    # Run the requested previous probe automatically. Its outputs are descriptive and
    # never enter the new training bank or validation selection.
    probe_output = run / "parent-probe.log"
    if not (run / "parent-probe-complete.json").exists():
      with probe_output.open("a") as log:
        print(f"自动 CPU 复验，日志 {probe_output}", flush=True)
        with child(
          [
            sys.executable,
            "-u",
            str(ROOT / "tools/probe_q1_stand_settling.py"),
            "--run-dir",
            str(args.settle_run),
          ],
          lock_fd,
          stdout=log,
        ) as probe:
          rc = probe.wait()
        if rc:
          print(f"旧回放诊断退出 {rc}，继续使用已校验的训练数据。", flush=True)
        save_json(run / "parent-probe-complete.json", {"return_code": rc})
    prepare_settling(run, args)
    if args.device == "cuda":
      # Persist the active-time allocation so that relaunching after an interruption
      # cannot reset the eight-hour budget. CPU smoke runs use short learner budgets.
      timing = run / "budget.json"
      if not timing.exists():
        prep = time.monotonic() - preparation_start
        reserve = min(900.0, training_budget * 0.10)
        save_json(
          timing,
          {
            "requested_seconds": training_budget,
            "preparation_seconds": prep,
            "reserved_for_evaluation_seconds": reserve,
            "learner_seconds": max(1, training_budget - prep - reserve),
          },
        )
      training_budget = json.loads(timing.read_text())["learner_seconds"]
      print(
        f"八卡训练预算 {training_budget / 3600:.2f} 小时，其余时间用于准备与验收。",
        flush=True,
      )
  else:
    prepare(run, args, references)
  reports = run / "validation"
  reports.mkdir(exist_ok=True)
  for attempt in range(2):
    path = latest(run.glob("attempt-*/learner/recovery_*.pt"))
    seconds = checkpoint_seconds(path)
    remaining = training_budget - seconds
    if remaining <= 0:
      break
    print(f"开始训练，剩余约 {remaining / 3600:.3f} 小时，恢复点 {path}。", flush=True)
    try:
      path = run_training(args, run, path, remaining, lock_fd)
      break
    except subprocess.CalledProcessError:
      if attempt:
        raise
      print("训练子进程退出，尝试从最近保存的模型恢复一次。", flush=True)
  if path is None or checkpoint_seconds(path) < training_budget:
    raise RuntimeError(
      "Training stopped early; rerun with the same run directory to resume"
    )
  report = reports / f"step_{checkpoint_number(path)}.json"
  if not report.exists():
    evaluate(run, path, "validation", report, args.workers, lock_fd)
  best = max(
    (json.loads(r.read_text()) for r in reports.glob("step_*.json")),
    key=settling_score if args.settle_run else rank_validation,
  )
  settle = False
  train_bank = run / "train.npz"
  if args.settle_run:
    # Compare the best finetune with its source and a fixed post-lift controller.
    best, settle, train_bank = select_settling(run, args, best, lock_fd)
  print(
    f"独立测试使用验证集选出的第 {best['update']} 轮模型，收稳接管 {settle}。",
    flush=True,
  )
  evaluate(
    run,
    Path(best["checkpoint"]),
    "test",
    final,
    args.workers,
    lock_fd,
    settle=settle,
    train_bank=train_bank,
  )
  print(f"训练及独立测试已完成，报告 {final}", flush=True)
  if args.settle_run:
    render_final(run, lock_fd)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument("--library", type=Path)
  source.add_argument(
    "--settle-run",
    type=Path,
    help="Finetune the selected policy from a completed overnight run",
  )
  parser.add_argument(
    "--run-dir", type=Path, required=True, help="Reuse this directory to resume"
  )
  parser.add_argument("--hours", type=float, default=8)
  parser.add_argument(
    "--device",
    choices=("cuda", "cpu"),
    default="cuda",
    help="cuda uses eight ranks; cpu is for smoke testing",
  )
  parser.add_argument(
    "--num-envs", type=int, default=4096, help="Total across all ranks"
  )
  parser.add_argument("--train-shards", type=int, default=64)
  parser.add_argument("--falls-per-class-per-shard", type=int, default=16)
  parser.add_argument("--validation-per-class", type=int, default=4)
  parser.add_argument("--test-per-class", type=int, default=32)
  parser.add_argument("--workers", type=int, default=16)
  parser.add_argument("--imitation-updates", type=int, default=600)
  parser.add_argument("--episode-steps", type=int, default=900)
  parser.add_argument("--seed", type=int, default=482170)
  args = parser.parse_args()
  if (
    not math.isfinite(args.hours)
    or args.hours <= 0
    or min(
      args.workers,
      args.train_shards,
      args.falls_per_class_per_shard,
      args.test_per_class,
      args.validation_per_class,
      args.num_envs,
    )
    < 1
    or args.episode_steps < 100
    or min(args.seed, args.imitation_updates) < 0
  ):
    parser.error("Invalid time, counts, episode length or seed")
  if args.device == "cuda" and args.num_envs % 8:
    parser.error("Total environment count must be divisible by eight")
  if args.settle_run:
    args.settle_run = args.settle_run.resolve()
    parent_recipe = json.loads((args.settle_run / "recipe.json").read_text())
    args.library = Path(parent_recipe["library"])
    previous = json.loads((args.settle_run / "test.json").read_text())
    args.parent = Path(previous["checkpoint"]).resolve()
    args.imitation_updates = 0
    if args.seed == 482170:
      args.seed = 973480
  args.library = args.library.resolve()
  run = args.run_dir.resolve()
  run.mkdir(parents=True, exist_ok=True)
  sys.path.insert(0, str(ROOT / "src"))
  os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(ROOT / "src"), str(ROOT / "tools"), os.environ.get("PYTHONPATH")])
  )
  os.environ["OMP_NUM_THREADS"] = "1"
  os.environ["OPENBLAS_NUM_THREADS"] = "1"
  os.environ["MUJOCO_GL"] = "disable"
  with (run / "campaign.lock").open("a") as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      print(f"这个训练目录已有任务运行。日志目录 {run}", flush=True)
      return

    def stop(signum, frame):
      raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    execute(args, run, lock.fileno())


if __name__ == "__main__":
  main()
