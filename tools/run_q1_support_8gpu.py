"""Fine-tune the floor prefix against the 10-tick Q1 support gate, then replay both policies."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from diagnose_q1_floor_handoff import ROOT, XML, original_policies
from run_q1_floor_8gpu import checkpoint_number, python_module


def train_command(
  checkpoint: Path, demo: Path, work: Path, args: argparse.Namespace
) -> list[str]:
  return [
    sys.executable,
    "-u",
    "-m",
    "torch.distributed.run",
    "--standalone",
    "--nproc-per-node",
    "8",
    "--module",
    "supermimic.recovery_train",
    "--device",
    "cuda",
    "--robot-xml",
    str(XML),
    "--goal",
    "support_handoff",
    "--starts",
    str(work / "train.npz"),
    "--output-dir",
    str(work / "learner"),
    "--init-actor",
    str(checkpoint),
    "--demonstration",
    str(demo),
    "--imitation-weight",
    "0.05",
    "--num-envs",
    str(args.num_envs),
    "--episode-steps",
    "500",
    "--stand-steps",
    "10",
    "--learning-rate",
    "0.0001",
    "--rollout-steps",
    "32",
    "--epochs",
    "2",
    "--minibatches",
    "4",
    "--cpu-threads",
    "1",
    "--save-interval",
    "32",
    "--updates",
    "10000000",
    "--max-wall-seconds",
    str(args.train_seconds),
  ]


def run(args: argparse.Namespace) -> None:
  from generate_q1_random_falls import generate
  from prepare_q1_support_bank import prepare

  from supermimic.recovery_fall_eval import pose_keys
  from supermimic.recovery_floor_handoff import compare_prefixes

  source = args.run_dir.resolve()
  checkpoint, demo, micro, deep, refs, _ = original_policies(source, args)
  work = Path(tempfile.mkdtemp(prefix="support-8gpu-", dir=source))
  print(f"本次稳定支撑训练目录 {work}", flush=True)
  preparation = prepare(
    source, checkpoint, demo, XML, work / "train.npz", workers=args.workers
  )
  print(json.dumps(preparation, ensure_ascii=False), flush=True)
  (work / "preparation.json").write_text(json.dumps(preparation, indent=2) + "\n")
  probe = work / "probe.npz"
  generate(XML, probe, 2, args.probe_seed, 3000)
  keys = set(pose_keys(probe))
  previous = [source / name for name in ("train.npz", "validation.npz", "test.npz")]
  for bank in [
    *previous,
    *source.glob("handoff-check-*/development.npz"),
    work / "train.npz",
  ]:
    if keys.intersection(pose_keys(bank)):
      raise ValueError(f"Probe overlaps {bank}; choose a fresh --probe-seed")

  def eval_args(weight: Path, bank: Path, name: str) -> list[str]:
    return python_module(
      "recovery_floor_handoff",
      "--robot-xml",
      XML,
      "--starts",
      probe,
      "--train-starts",
      bank,
      "--checkpoint",
      weight,
      "--micro-checkpoint",
      micro,
      "--deep-checkpoint",
      deep,
      "--deep-starts",
      refs,
      "--workers",
      args.workers,
      "--output",
      work / f"{name}.json",
      "--trace-dir",
      work / f"{name}-traces",
    )

  cpu_env = os.environ | {"CUDA_VISIBLE_DEVICES": ""}
  print(f"八卡开始训练，预算 {args.train_seconds} 秒。CPU 同时复验原策略。", flush=True)
  with (work / "baseline.log").open("w") as log:
    original = subprocess.Popen(
      eval_args(checkpoint, source / "train.npz", "baseline"),
      env=cpu_env,
      stdout=log,
      stderr=subprocess.STDOUT,
    )
    try:
      subprocess.run(train_command(checkpoint, demo, work, args), check=True)
      if original.wait():
        raise RuntimeError(
          f"Original policy evaluation failed: {(work / 'baseline.log').read_text()[-2500:]}"
        )
    finally:
      if original.poll() is None:
        original.terminate()
        original.wait()

  final = max((work / "learner").glob("recovery_*.pt"), key=checkpoint_number)
  print(f"复验本轮最后一个 checkpoint {final.name}", flush=True)
  subprocess.run(
    eval_args(final, work / "train.npz", "specialist"), env=cpu_env, check=True
  )
  baseline, specialist = (
    json.loads((work / f"{arm}.json").read_text()) for arm in ("baseline", "specialist")
  )
  result = compare_prefixes(baseline, specialist)
  (work / "comparison.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )
  print(
    json.dumps({k: v for k, v in result.items() if k != "per_pose"}, allow_nan=False),
    flush=True,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--run-dir", type=Path, required=True, help="Completed original Q1 floor run"
  )
  parser.add_argument("--train-seconds", type=int, default=180)
  parser.add_argument(
    "--num-envs",
    type=int,
    default=1024,
    help="Global parallel environments across 8 cards",
  )
  parser.add_argument("--probe-seed", type=int, default=41021)
  parser.add_argument(
    "--workers", type=int, default=6, help="CPU processes for start mining and replay"
  )
  parser.add_argument("--micro-checkpoint", type=Path)
  parser.add_argument("--deep-checkpoint", type=Path)
  parser.add_argument("--deep-starts", type=Path)
  args = parser.parse_args()
  if (
    min(args.train_seconds, args.num_envs, args.workers) < 1
    or args.num_envs % 8
    or args.probe_seed < 0
  ):
    parser.error(
      "Use positive budgets, num-envs divisible by 8, and a nonnegative probe seed"
    )
  sys.path.insert(0, str(ROOT / "src"))
  os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
  )
  os.environ["OMP_NUM_THREADS"] = "1"
  os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
  import torch

  if torch.cuda.device_count() < 8 or not torch.distributed.is_nccl_available():
    parser.error("This training run requires eight visible GPUs and PyTorch NCCL")
  run(args)


if __name__ == "__main__":
  main()
