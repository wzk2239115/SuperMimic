"""Train a Q1 policy from a terrain task sentence, then test frozen weights on mixed routes."""

import argparse
import fcntl
import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from supermimic.terrain_task import EXAMPLE, compile_task, compile_with_llm, from_spec


def save_json(path, value):
  with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
    json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
    stream.write("\n")
  os.replace(stream.name, path)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  inp = p.add_mutually_exclusive_group(required=True)
  inp.add_argument("--task", help=EXAMPLE)
  inp.add_argument("--spec", type=Path, help="JSON task definition")
  p.add_argument(
    "--llm",
    action="store_true",
    help="Compile the sentence with the configured chat-completions endpoint",
  )
  p.add_argument("--run-dir", required=True, type=Path)
  p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
  p.add_argument("--ranks", type=int, default=8)
  p.add_argument("--worlds-per-rank", type=int, default=256)
  p.add_argument("--rollout-steps", type=int, default=32)
  p.add_argument("--hours", type=float, default=8)
  p.add_argument("--max-updates", type=int, default=1_000_000)
  p.add_argument("--test-routes", type=int, default=24)
  p.add_argument("--required-rate", type=float, default=0.8)
  p.add_argument("--eval-workers", type=int, default=6)
  p.add_argument("--seed", type=int, default=73191)
  a = p.parse_args()
  if (
    min(
      a.ranks,
      a.worlds_per_rank,
      a.rollout_steps,
      a.max_updates,
      a.eval_workers,
      a.test_routes,
    )
    < 1
    or not 0 < a.hours < math.inf
    or not 0 < a.required_rate <= 1
    or a.seed < 0
    or (a.worlds_per_rank * a.rollout_steps) % 4
    or (a.llm and a.spec)
  ):
    p.error("Invalid budget, batch size, or task options")
  run = a.run_dir.resolve()
  run.mkdir(parents=True, exist_ok=True)
  os.environ.setdefault("MUJOCO_GL", "disable")
  with (run / "job.lock").open("a") as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      print("任务已在运行", run)
      return
    existing = run / "recipe.json"
    old = json.loads(existing.read_text()) if existing.exists() else None
    if a.spec:
      task = from_spec(json.loads(a.spec.read_text()))
    elif a.llm and old and old["instruction"] == a.task and old["compiler"] == "llm":
      task = from_spec(old["task"])
    else:
      task = compile_with_llm(a.task) if a.llm else compile_task(a.task)
    import torch

    from supermimic.robot import Q1Robot
    from supermimic.terrain_train import XML

    recipe = {
      k: v
      for k, v in vars(a).items()
      if k not in ("task", "spec", "llm", "run_dir", "eval_workers")
    }
    recipe.update(
      version=1,
      asset_sha256=Q1Robot(XML).asset_sha256,
      compiler="spec" if a.spec else "llm" if a.llm else "grammar",
      instruction=a.task,
      task={**asdict(task), "skills": list(task.skills)},
    )
    if old and old != recipe:
      raise ValueError("此目录已经绑定其他任务或预算，请使用新的运行目录")
    save_json(existing, recipe)
    print("任务定义", json.dumps(recipe["task"], ensure_ascii=False), flush=True)
    report = run / "mixed-test.json"
    if report.is_file():
      result = json.loads(report.read_text())
      print("已有独立测试", result["passed"], "/", result["evaluated"], report)
      return
    ckpt = run / "policy.pt"
    complete = (
      ckpt.is_file()
      and torch.load(ckpt, map_location="cpu", weights_only=True)["completed"]
    )
    if not complete:
      if a.device == "cuda" and torch.cuda.device_count() < a.ranks:
        raise ValueError(
          f"需要 {a.ranks} 张可见 GPU，当前为 {torch.cuda.device_count()}"
        )
      cmd = [sys.executable, "-u"]
      if a.ranks > 1:
        # All ranks run on this host; explicitly use IPv4 even on notebooks with unusable hostnames.
        with socket.socket() as port:
          port.bind(("127.0.0.1", 0))
          master_port = str(port.getsockname()[1])
        cmd += [
          "-m",
          "torch.distributed.run",
          "--master-addr",
          "127.0.0.1",
          "--master-port",
          master_port,
          "--nproc-per-node",
          str(a.ranks),
          "--module",
          "supermimic.terrain_train",
        ]
      else:
        cmd += ["-m", "supermimic.terrain_train"]
      from supermimic.launch import runtime_environment

      proc = subprocess.Popen(
        [*cmd, str(run)],
        env=runtime_environment(),
        start_new_session=True,
        pass_fds=(lock.fileno(),),
      )

      def stop(signum, frame):
        raise KeyboardInterrupt

      old_handler = signal.signal(signal.SIGTERM, stop)
      try:
        if proc.wait():
          raise RuntimeError(
            "训练进程退出，详见上面的日志。相同命令可从最近保存点继续。"
          )
      finally:
        signal.signal(signal.SIGTERM, old_handler)
        if proc.poll() is None:
          os.killpg(proc.pid, signal.SIGTERM)
          try:
            proc.wait(timeout=30)
          except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    from supermimic.terrain_eval import evaluate

    evaluate(run, a.eval_workers)
    print("验收报告", report, "回放", run / "mixed-route-000.gif", flush=True)


if __name__ == "__main__":
  main()
