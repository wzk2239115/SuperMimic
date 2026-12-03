"""Tune the Q1 settling controller on eight GPUs, then compare it with the incumbent on fresh falls."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from run_q1_floor_8gpu import ROOT, XML

sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "src") not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
  os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH")))
  )
os.environ["MUJOCO_GL"] = "disable"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
from diagnose_q1_side import diagnose
from eval_q1_settling_candidate import rows as incumbent_rows
from train_q1_floor_overnight import child, generate_bank, render_final, save_json

from supermimic.recovery_deep_distill import digest
from supermimic.recovery_fall_eval import Config, evaluate_rows, pose_keys
from supermimic.recovery_fall_eval import run as native_eval
from supermimic.recovery_floor import FLOOR_CLASSES, FloorRecoveryEnv
from supermimic.recovery_side_settle import NativeSideController, Settings, SideSettler
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_train import checkpoint_on, policy_from_checkpoint
from supermimic.robot import Q1Robot


def read(path):
  return json.loads(path.read_text())


def population(rng, count, elites):
  result = [Settings(), *elites]
  if not elites:
    # Include single-change controls before exploring combinations.
    controls = [
      replace(Settings(), **change)
      for change in (
        {"retry": True},
        {"ramp": 95},
        {"height": 0.385},
        {"dwell": 10},
        {"load_gain": -0.06},
        {"load_gain": 0.06},
        {"knee_flex": 0.32},
      )
    ]
    result.extend(controls[: max(0, count - 2)])
  ranges = {
    "height": (0.37, 0.409),
    "torso_cos": (0.73, 0.92),
    "dwell": (3, 16),
    "ramp": (28, 140),
    "load_gain": (-0.12, 0.12),
    "knee_flex": (0.12, 0.42),
  }
  while len(result) < count:
    parent = (
      elites[rng.integers(len(elites))] if elites and rng.random() < 0.75 else None
    )
    values = {}
    for k, (a, b) in ranges.items():
      v = (
        rng.uniform(a, b)
        if parent is None
        else np.clip(getattr(parent, k) + rng.normal(0, (b - a) * 0.15), a, b)
      )
      values[k] = int(round(v)) if k in ("dwell", "ramp") else round(float(v), 5)
    result.append(Settings(**values, retry=bool(rng.random() < 0.8)))
  return result[:count]


def sample_training_rows(path, seed, per_class):
  with np.load(path, allow_pickle=False) as data:
    labels = data["pose_class"]
  rng = np.random.default_rng(seed)
  ids = []
  for pose in FLOOR_CLASSES:
    pool = np.flatnonzero(labels == pose)
    if not len(pool):
      raise ValueError(f"Missing training class {pose}")
    count = min(len(pool), per_class * (3 if pose == "left_side" else 1))
    ids.extend(rng.choice(pool, count, replace=False).tolist())
  return ids, labels[ids].tolist()


@torch.inference_mode()
def worker(work, generation):
  torch.set_num_threads(1)
  recipe = read(work / "recipe.json")
  spec = read(work / f"round-{generation}.json")
  rank = int(os.environ.get("LOCAL_RANK", 0)) if recipe["device"] == "cuda" else 0
  ranks = 8 if recipe["device"] == "cuda" else 1
  device = f"cuda:{rank}" if ranks == 8 else "cpu"
  if ranks == 8:
    torch.cuda.set_device(rank)
  candidates = [Settings(**v) for v in spec["candidates"]]
  ids = torch.tensor(spec["indices"], device=device)
  indices = list(range(rank, len(candidates), ranks))
  robot = Q1Robot(XML).to(device)
  starts = RecoveryStarts.load(Path(recipe["train_bank"]), robot, device)
  payload = checkpoint_on(Path(recipe["checkpoint"]), robot, device)
  horizon = payload["episode_steps"]
  n = len(ids)
  env = FloorRecoveryEnv(robot, starts, n * len(indices), device, horizon, 100)
  model = policy_from_checkpoint(payload, env, device)
  obs, _ = env.reset(
    torch.arange(env.num_envs, device=device), ids.repeat(len(indices))
  )
  ctl = SideSettler(env, [candidates[i] for i in indices for _ in range(n)])
  longest = torch.zeros_like(env.stand_count)
  for step in range(1, horizon + 1):
    act = ctl.action(model.deterministic(obs))
    obs, *_ = env.step(act)
    ctl.observe_warp(step)
    longest = torch.maximum(longest, env.stand_count.clamp_max(100))
  scores = longest.reshape(len(indices), n).tolist()
  save_json(
    work / f"round-{generation}-rank-{rank}.json",
    dict(zip(map(str, indices), scores, strict=True)),
  )


def rank_scores(score, labels, baseline):
  left = np.asarray(labels) == "left_side"

  def rates(x):
    wins = np.asarray(x) >= 100
    return wins[left].mean(), np.mean(
      [wins[np.asarray(labels) == c].mean() for c in FLOOR_CLASSES]
    )

  left_rate, overall = rates(score)
  old_l, old = rates(baseline)
  return (
    left_rate > old_l and overall > old,
    min(left_rate - old_l, overall - old),
    overall,
    left_rate,
    np.mean(score),
  )


def adaptive_rows(cfg, indices, examples):
  settings = Settings(**cfg.settings)
  return evaluate_rows(
    cfg,
    indices,
    examples,
    lambda c, e, m, meter: lambda: NativeSideController(e, m, settings),
  )


@dataclass
class CandidateConfig(Config):
  settings: dict | None = None


def assess(cfg, setting, report):
  if not report.exists():
    with TemporaryDirectory(dir=report.parent) as tmp:
      # References to any traces in the JSON must survive the temporary JSON write.
      cand = CandidateConfig(
        **vars(replace(cfg, output=Path(tmp) / "result.json")), settings=asdict(setting)
      )
      # trace_dir is optional. A fresh destination also allows retrying interrupted evals.
      if cand.trace_dir:
        cand.trace_dir = Path(mkdtemp(prefix="replay-", dir=report.parent)) / "traces"
      original = setting == Settings()
      native_eval(
        cand,
        incumbent_rows if original else adaptive_rows,
        experiment={
          "controller": "policy_then_settle" if original else "adaptive_settle",
          "settings": asdict(setting),
        },
      )
      os.replace(cand.output, report)
  return read(report)


def paired(old, new):
  if old["heldout_sha256"] != new["heldout_sha256"]:
    raise ValueError("Different paired banks")
  classes = {}
  for a, b in zip(old["episodes"], new["episodes"], strict=True):
    if (a["start_index"], a["pose_class"]) != (b["start_index"], b["pose_class"]):
      raise ValueError("Unpaired starts")
    row = classes.setdefault(
      a["pose_class"], dict(n=0, baseline=0, candidate=0, gained=0, lost=0)
    )
    row["n"] += 1
    row["baseline"] += a["stand_passed"]
    row["candidate"] += b["stand_passed"]
    row["gained"] += int(b["stand_passed"] and not a["stand_passed"])
    row["lost"] += int(a["stand_passed"] and not b["stand_passed"])
  return dict(
    overall=[old["stand_passed"], new["stand_passed"]],
    total=old["evaluated_starts"],
    per_pose=classes,
  )


def search(args, work, lock_fd):
  archive = read(args.source_run / "test.json")
  chosen = read(args.source_run / "selected-controller.json")
  if (
    archive.get("controller") != "policy_then_settle"
    or chosen["controller"] != "policy_then_settle"
    or not archive.get("checked_pose_overlap")
  ):
    raise ValueError("Expected the winning policy_then_settle report")
  checkpoint, train = Path(archive["checkpoint"]), Path(chosen["train_bank"])
  old_test = Path(archive["start_bank"])
  if (
    Path(chosen["checkpoint"]).resolve() != checkpoint.resolve()
    or digest(checkpoint) != archive["checkpoint_sha256"]
    or digest(train) != archive["training_sha256"]
    or digest(old_test) != archive["heldout_sha256"]
  ):
    raise ValueError("Previous checkpoint or bank does not match the tested artifact")
  recipe = dict(
    version=1,
    source=str(args.source_run),
    checkpoint=str(checkpoint),
    train_bank=str(train),
    checkpoint_sha256=archive["checkpoint_sha256"],
    training_sha256=archive["training_sha256"],
    previous_test_sha256=archive["heldout_sha256"],
    device=args.device,
    rounds=args.rounds,
    candidates=args.candidates,
    seed=args.seed,
    search_per_class=args.search_per_class,
    validation_per_class=args.validation_per_class,
    test_per_class=args.test_per_class,
  )
  if (work / "recipe.json").exists() and read(work / "recipe.json") != recipe:
    raise ValueError("Run directory already belongs to a different experiment")
  save_json(work / "recipe.json", recipe)
  cfg = Config(
    XML, old_test, checkpoint, work / "unused", train_starts=train, workers=args.workers
  )
  diag = work / "side-diagnosis.json"
  if not diag.exists():
    print("复现上一轮左右侧卧，测量失败发生在接管前还是接管后。", flush=True)
    save_json(diag, diagnose(cfg, archive, args.workers))
  for label, row in read(diag)["by_side"].items():
    print(
      label,
      "原控制器",
      json.dumps(row["outcomes"]),
      "最长站稳中断条件",
      json.dumps(row["failed_episodes_by_longest_hold_break"]),
      flush=True,
    )
  print("逐帧诊断", diag, flush=True)
  if (work / "paired-test.json").exists():
    print("独立同起点对照", json.dumps(read(work / "paired-test.json")), flush=True)
    render_final(work, lock_fd)
    return
  if args.device == "cuda" and torch.cuda.device_count() < 8:
    raise RuntimeError("Eight visible CUDA GPUs are required")
  rng = np.random.default_rng(args.seed)
  elites = []
  finalists = []
  for g in range(args.rounds):
    settings = population(rng, args.candidates, elites)
    ids, labels = sample_training_rows(train, args.seed + g + 1, args.search_per_class)
    save_json(
      work / f"round-{g}.json",
      dict(indices=ids, candidates=[asdict(s) for s in settings]),
    )
    files = [
      work / f"round-{g}-rank-{r}.json"
      for r in range(8 if args.device == "cuda" else 1)
    ]
    if not all(p.exists() for p in files):
      print(
        f"第 {g + 1}/{args.rounds} 轮，{len(settings)} 组参数，各自从 {len(ids)} 个相同训练姿态开始。",
        flush=True,
      )
      cmd = [sys.executable, "-u"]
      if args.device == "cuda":
        cmd += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "8"]
      cmd += [
        str(Path(__file__).resolve()),
        "--worker",
        str(work),
        "--generation",
        str(g),
      ]
      with child(cmd, lock_fd) as sub:
        if status := sub.wait():
          raise subprocess.CalledProcessError(status, cmd)
    scores = {int(k): v for path in files for k, v in read(path).items()}
    ranked = sorted(
      range(1, len(settings)),
      key=lambda i: rank_scores(scores[i], labels, scores[0]),
      reverse=True,
    )
    elites = list(dict.fromkeys(settings[i] for i in ranked))[: min(6, len(ranked))]
    finalists.extend(elites[:2])
  # Exclude both earlier campaigns' holdouts; the old parent may have won again.
  prior = read(args.source_run / "recipe.json")
  exclude_dirs = [args.source_run]
  if prior.get("settle_run"):
    exclude_dirs.append(Path(prior["settle_run"]))
  seen = set(pose_keys(train))
  for d in exclude_dirs:
    for f in ("train.npz", "validation.npz", "test.npz"):
      seen.update(pose_keys(d / f))
  for label, n, offset in (
    ("validation", args.validation_per_class, 201),
    ("test", args.test_per_class, 301),
  ):
    path = work / f"{label}.npz"
    if not path.exists():
      generate_bank(XML, path, n, args.seed + offset)
    keys = pose_keys(path)
    if len(keys) != len(set(keys)) or seen.intersection(keys):
      raise ValueError(f"{label} overlaps another bank")
    seen.update(keys)
  cfg = replace(cfg, starts=work / "validation.npz")
  ref = assess(cfg, Settings(), work / "validation-baseline.json")
  winner = Settings()
  best_pair = paired(ref, ref)
  for i, s in enumerate(dict.fromkeys(finalists)):
    result = assess(cfg, s, work / f"validation-candidate-{i}.json")
    pair = paired(ref, result)
    bypose = pair["per_pose"]
    if (
      pair["overall"][1] > pair["overall"][0]
      and bypose["left_side"]["candidate"] > bypose["left_side"]["baseline"]
    ):

      def merit(p):
        return (
          p["overall"][1],
          p["per_pose"]["left_side"]["candidate"],
          min(v["candidate"] for v in p["per_pose"].values()),
        )

      if merit(pair) > merit(best_pair):
        winner, best_pair = s, pair
  save_json(
    work / "selected-controller.json",
    dict(
      checkpoint=str(checkpoint),
      train_bank=str(train),
      settings=asdict(winner),
      controller="policy_then_settle" if winner == Settings() else "adaptive_settle",
      validation=best_pair,
    ),
  )
  cfg = replace(
    cfg,
    starts=work / "test.npz",
    trace_dir=work / "test-traces" if winner == Settings() else None,
  )
  base = assess(cfg, Settings(), work / "test-baseline.json")
  if winner == Settings():
    save_json(work / "test.json", base)
    final = base
  else:
    final = assess(
      replace(cfg, trace_dir=work / "test-traces"), winner, work / "test.json"
    )
  result = paired(base, final)
  save_json(work / "paired-test.json", result)
  print("独立同起点对照", json.dumps(result), flush=True)
  render_final(work, lock_fd)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--source-run", type=Path)
  p.add_argument("--run-dir", type=Path)
  p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
  p.add_argument("--generation", type=int, help=argparse.SUPPRESS)
  p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
  p.add_argument("--workers", type=int, default=16)
  p.add_argument("--rounds", type=int, default=4)
  p.add_argument("--candidates", type=int, default=96)
  p.add_argument("--search-per-class", type=int, default=6)
  p.add_argument("--validation-per-class", type=int, default=16)
  p.add_argument("--test-per-class", type=int, default=32)
  p.add_argument("--seed", type=int, default=1752613)
  a = p.parse_args()
  if a.worker:
    worker(a.worker, a.generation)
    return
  if (
    not a.source_run
    or not a.run_dir
    or a.seed < 0
    or min(
      a.rounds,
      a.workers,
      a.validation_per_class,
      a.test_per_class,
      a.search_per_class,
      a.candidates,
    )
    < 1
  ):
    p.error("Supply source/run directories and positive counts")
  if a.candidates < 2 or (a.device == "cuda" and a.candidates % 8):
    p.error("Use at least two candidates, evenly split across eight GPUs")
  a.source_run = a.source_run.resolve()
  work = a.run_dir.resolve()
  work.mkdir(exist_ok=True, parents=True)
  with (work / "search.lock").open("a") as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      print(f"任务已经在运行 {work}", flush=True)
      return

    def stop(signum, frame):
      raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    search(a, work, lock.fileno())


if __name__ == "__main__":
  main()
