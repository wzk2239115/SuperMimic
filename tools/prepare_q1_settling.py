"""Collect post-lift resets from the old policy on training-only Q1 floor starts."""

import multiprocessing
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from run_q1_floor_8gpu import XML


def harvest(job):
  import torch

  from supermimic.recovery_floor import FloorRecoveryEnv
  from supermimic.recovery_starts import RecoveryStarts
  from supermimic.recovery_train import checkpoint_on, policy_from_checkpoint
  from supermimic.robot import Q1Robot

  bank, checkpoint, indices = job
  torch.set_num_threads(1)
  robot = Q1Robot(XML)
  starts = RecoveryStarts.load(bank, robot, "cpu")
  env = FloorRecoveryEnv(robot, starts, 1, "cpu")
  model = policy_from_checkpoint(checkpoint_on(checkpoint, robot, "cpu"), env, "cpu")
  out = []
  with torch.inference_mode():
    for index in indices:
      obs, _ = env.reset(torch.tensor([0]), torch.tensor([index]))
      flags = env.support_contacts
      captures = set()
      high_at = None
      data = env.simulator.cpu_data[0]
      for tick in range(450):
        obs, _, _, _, _ = env.step(model.deterministic(obs))
        if data.warning.number.any():
          break
        if not (
          flags[0, :2].all() and not flags[0, 2] and env.foot_load_bw[0].min() >= 0.08
        ):
          continue
        h = data.qpos[2]
        if h >= 0.39 and high_at is None:
          high_at = tick
        if h < 0.31:
          continue
        phase = "rising" if h < 0.39 else ("late" if tick >= high_at + 35 else "high")
        if phase in captures:
          continue
        captures.add(phase)
        target = (
          robot.default_q
          + env.simulator.context[0, robot.context_layout.motor_offset]
          + env.simulator.action_scale * env.simulator.last_action[0]
        )
        out.append(
          (
            data.qpos.copy(),
            data.qvel.copy(),
            target.numpy().copy(),
            "settle_" + starts.labels[int(starts.class_ids[index])],
          )
        )
        if phase == "late":
          break
  return out


def prepare_settling(run, args):
  from train_q1_floor_overnight import generate_bank

  from supermimic.recovery_fall_eval import pose_keys
  from supermimic.recovery_floor import FLOOR_CLASSES

  source = args.settle_run / "train.npz"
  train = run / "train.npz"
  if not train.exists():
    with np.load(source, allow_pickle=False) as data:
      arrays = {k: data[k] for k in data.files}
    labels = arrays["pose_class"]
    rng = np.random.default_rng(args.seed)
    indices = []
    for label in FLOOR_CLASSES:
      options = np.flatnonzero(labels == label)
      if not len(options):
        raise ValueError(f"No original training falls for {label}")
      indices.extend(rng.choice(options, min(32, len(options)), replace=False).tolist())
    workers = min(args.workers, len(indices))
    print(
      f"从原训练库滚动 {len(indices)} 个倒地起点，采集抬身和接近站立的真实仿真状态。",
      flush=True,
    )
    with ProcessPoolExecutor(
      max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
      jobs = [(source, args.parent, indices[i::workers]) for i in range(workers)]
      entries = [row for chunk in pool.map(harvest, jobs) for row in chunk]
    if entries:
      for i, key in enumerate(("qpos", "qvel", "joint_target_rad", "pose_class")):
        arrays[key] = np.concatenate((arrays[key], np.asarray([r[i] for r in entries])))
    print(f"加入 {len(entries)} 个收稳起点；保留原倒地起点和示范站姿。", flush=True)
    with tempfile.TemporaryDirectory(dir=run) as tmp:
      file = Path(tmp) / train.name
      np.savez_compressed(file, **arrays)
      os.replace(file, train)
  # Explicitly exclude old validation and test cases from both new evaluation splits.
  seen = (
    set(pose_keys(train))
    | set(pose_keys(args.settle_run / "validation.npz"))
    | set(pose_keys(args.settle_run / "test.npz"))
  )
  for split, count, offset in (
    ("validation", args.validation_per_class, 1),
    ("test", args.test_per_class, 2),
  ):
    path = run / f"{split}.npz"
    if not path.exists():
      generate_bank(XML, path, count, args.seed + offset)
    keys = pose_keys(path)
    if seen.intersection(keys) or len(keys) != len(set(keys)):
      raise ValueError(f"{split} overlaps another pose bank")
    seen.update(keys)
