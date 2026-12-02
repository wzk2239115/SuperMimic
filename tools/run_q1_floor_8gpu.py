"""Train Q1 ground recovery on eight GPUs and score independent floor starts on CPU."""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"


def python_module(module: str, *args: object) -> list[str]:
  return [sys.executable, "-u", "-m", f"supermimic.{module}", *map(str, args)]


def make_demonstration(run: Path, args: argparse.Namespace) -> Path:
  from supermimic.recovery_token_actor import load_demonstration
  from supermimic.robot import Q1Robot

  demo = args.demo or run / "demonstration.npz"
  if not args.demo:
    common = python_module(
      "recovery_micro_eval",
      "--robot-xml",
      XML,
      "--starts",
      args.roll_run / "search-starts.npz",
      "--candidate",
      args.roll_run / "candidates/rank2_start1.npz",
      "--checkpoint",
      args.micro_run / "train/recovery_120.pt",
      "--deep-starts",
      args.deep_run / "train.npz",
      "--deep-checkpoint",
      args.roll_run / "deep/deep_support_policy.pt",
      "--demo-output",
      demo,
    )
    subprocess.run(
      [*common, "--auto-handoff", "--output", str(run / "teacher-auto.json")],
      check=True,
    )
    if not demo.is_file():
      print("自动交接未通过，复验训练窗口的第一帧以提取成功示范。", flush=True)
      subprocess.run(
        [
          *common,
          "--heldout",
          str(args.micro_run / "window/train.npz"),
          "--allow-training-bank",
          "--max-starts",
          "1",
          "--output",
          str(run / "teacher-replay.json"),
        ],
        check=True,
      )
    if not demo.is_file():
      raise RuntimeError(f"两次回放都未通过站稳验收。诊断已写入 {run}")
  load_demonstration(demo, Q1Robot(XML), "cpu")
  return demo


def checkpoint_number(path: Path) -> int:
  return int(path.stem.split("_")[-1])


def eval_command(
  run: Path, checkpoint: Path, split: str, report: Path, workers: int
) -> list[str]:
  cmd = python_module(
    "recovery_fall_eval",
    "--robot-xml",
    XML,
    "--starts",
    run / f"{split}.npz",
    "--checkpoint",
    checkpoint,
    "--output",
    report,
    "--train-starts",
    run / "train.npz",
    "--workers",
    workers,
  )
  if split == "test":
    cmd += ["--trace-dir", str(run / "test-traces")]
  return cmd


def rank_validation(d: dict) -> tuple:
  # Prioritize the worst-covered class, then total passes. Prefer the latest on ties.
  rates = [row["success_rate"] for row in d["per_pose_class"].values()]
  # Distinguish early checkpoints even when all standing counts are zero.
  episodes = d["episodes"]
  lift = sum(row["first_supported_lift_step"] is not None for row in episodes)
  supported = sum(row["first_bilateral_support_step"] is not None for row in episodes)
  return min(rates), d["stand_passed"], lift, supported, d["update"]


def train_and_validate(run: Path, demo: Path, args: argparse.Namespace) -> None:
  target = run / "learner"
  train = [
    sys.executable,
    "-u",
    "-m",
    "torch.distributed.run",
    "--standalone",
    "--nproc-per-node",
    "8",
    "--module",
    "supermimic.recovery_train",
    "--robot-xml",
    str(XML),
    "--starts",
    str(run / "train.npz"),
    "--output-dir",
    str(target),
    "--goal",
    "floor_recovery",
    "--device",
    "cuda",
    "--num-envs",
    str(args.num_envs),
    "--rollout-steps",
    "48",
    "--episode-steps",
    "1800",
    "--stand-steps",
    "100",
    "--cpu-threads",
    "1",
    "--epochs",
    "2",
    "--minibatches",
    "4",
    "--save-interval",
    "24",
    "--demonstration",
    str(demo),
    "--updates",
    "10000000",
    "--max-wall-seconds",
    str(max(1, round(args.hours * 3600))),
  ]
  (run / "validation").mkdir()
  scored: dict[int, Path] = {}
  checked_update = 0
  scoring = None
  with subprocess.Popen(train) as learner:
    try:
      while True:
        try:
          status = learner.wait(timeout=5)
        except subprocess.TimeoutExpired:
          status = None
        if scoring is not None and (scoring.poll() is not None or status is not None):
          if scoring.wait() == 0:
            scored[checked_update] = target / f"recovery_{checked_update}.pt"
          else:
            print(f"第 {checked_update} 轮 CPU 验证失败，请查看上方日志。", flush=True)
          scoring = None
        if status is not None:
          if status:
            raise subprocess.CalledProcessError(status, train)
          break
        if scoring is None:
          available = list(target.glob("recovery_*.pt"))
          if available:
            ckpt = max(available, key=checkpoint_number)
            update = checkpoint_number(ckpt)
            if checked_update == 0 or update >= checked_update + 240:
              report = run / "validation" / f"step_{update}.json"
              scoring = subprocess.Popen(
                eval_command(run, ckpt, "validation", report, args.eval_workers)
              )
              checked_update = update
    finally:
      if learner.poll() is None:
        learner.terminate()
      if scoring is not None and scoring.poll() is None:
        scoring.terminate()
        scoring.wait()

  latest = max(target.glob("recovery_*.pt"), key=checkpoint_number)
  step = checkpoint_number(latest)
  if step not in scored:
    report = run / "validation" / f"final_{step}.json"
    subprocess.run(
      eval_command(run, latest, "validation", report, args.eval_workers), check=True
    )
    scored[step] = latest

  def validation_score(update: int) -> tuple:
    final_report = run / "validation" / f"final_{update}.json"
    path = (
      final_report
      if final_report.exists()
      else run / "validation" / f"step_{update}.json"
    )
    d = json.loads(path.read_text())
    return rank_validation(d)

  best_step = max(scored, key=validation_score)
  print(f"独立测试使用第 {best_step} 轮。最终报告 {run / 'test.json'}", flush=True)
  subprocess.run(
    eval_command(run, scored[best_step], "test", run / "test.json", args.eval_workers),
    check=True,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--roll-run", type=Path, help="Existing q1-roll-search run")
  parser.add_argument("--micro-run", type=Path, help="Existing q1-micro-lift run")
  parser.add_argument("--deep-run", type=Path, help="Existing q1-deep-support run")
  parser.add_argument(
    "--demo", type=Path, help="Reuse an exported, successful Q1 teacher NPZ"
  )
  parser.add_argument(
    "--hours", type=float, default=1.0, help="GPU learning time budget (default: 1)"
  )
  parser.add_argument(
    "--num-envs", type=int, default=2048, help="Total across eight cards"
  )
  parser.add_argument("--eval-workers", type=int, default=6)
  parser.add_argument(
    "--train-shards", type=int, default=8, help="48 settled training falls per shard"
  )
  parser.add_argument("--output-root", type=Path, default=ROOT / "logs")
  args = parser.parse_args()
  if not (
    0 < args.hours
    and math.isfinite(args.hours)
    and args.num_envs >= 8
    and args.num_envs % 8 == 0
    and args.eval_workers > 0
    and 1 <= args.train_shards <= 64
  ):
    parser.error(
      "Require positive hours/workers, num-envs divisible by 8, and 1–64 training shards"
    )
  refs = [args.roll_run, args.micro_run, args.deep_run]
  if not (
    (args.demo is not None and not any(refs)) or (args.demo is None and all(refs))
  ):
    parser.error(
      "Supply --roll-run, --micro-run and --deep-run together, or use --demo"
    )
  os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
  )
  os.environ["OMP_NUM_THREADS"] = "1"
  sys.path.insert(0, str(ROOT / "src"))
  import torch
  from prepare_q1_floor_banks import prepare

  if torch.cuda.device_count() < 8 or not torch.distributed.is_nccl_available():
    parser.error("Eight visible CUDA GPUs and PyTorch with NCCL are required")
  args.output_root.mkdir(parents=True, exist_ok=True)
  run = Path(tempfile.mkdtemp(dir=args.output_root.resolve(), prefix="q1-floor-8gpu-"))
  print(f"本次 Q1 倒地恢复实验目录 {run}", flush=True)
  demo = make_demonstration(run, args)
  prepare(run, XML, demo, args.train_shards)
  train_and_validate(run, demo, args)


if __name__ == "__main__":
  main()
