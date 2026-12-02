"""Build disjoint Q1 recovery banks and retain physical reverse-curriculum starts."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from generate_q1_random_falls import MODES, generate

from supermimic.recovery_token_actor import PHASE_NAMES


def build_training_bank(
  files: list[Path], demonstration: Path, output: Path, *, additional_demos=()
) -> None:
  fields = ("qpos", "qvel", "joint_target_rad", "pose_class")
  rows: dict[str, list[np.ndarray]] = {k: [] for k in fields}
  metadata = ("robot_name", "root_quat_order", "robot_joint_names", "asset_sha256")
  model = None
  for clip in (demonstration, *additional_demos):
    with np.load(clip, allow_pickle=False) as demo:
      if demo["stand_passed"].item() is not True:
        raise ValueError("Expected a demonstration that completed standing")
      if model is not None and any(
        not np.array_equal(model[k], demo[k]) for k in metadata
      ):
        raise ValueError(f"{clip}: robot assets differ")
      model = {key: demo[key] for key in metadata}
      phase_ids = demo["phase_ids"]
      if not np.array_equal(np.unique(phase_ids), np.arange(len(PHASE_NAMES))):
        raise ValueError("Recovery demonstration must include all three phases")
      for phase, label in enumerate(PHASE_NAMES):
        ticks = np.flatnonzero(phase_ids == phase)[::4]
        for key in fields[:-1]:
          rows[key].append(demo[key][ticks])
        rows["pose_class"].append(np.full(len(ticks), f"demo_{label}"))

  for path in files:
    with np.load(path, allow_pickle=False) as bank:
      if any(not np.array_equal(model[k], bank[k]) for k in metadata):
        raise ValueError(f"{path} does not match the Q1 demonstration model")
      if set(bank["pose_class"].tolist()) != set(MODES):
        raise ValueError(f"{path} is missing settled fall classes")
      for key in ("qpos", "qvel", "pose_class"):
        rows[key].append(bank[key])
      rows["joint_target_rad"].append(bank["qpos"][:, 7:].copy())

  with output.open("xb") as stream:
    np.savez_compressed(
      stream, **model, **{k: np.concatenate(v) for k, v in rows.items()}
    )


def prepare(directory: Path, xml: Path, demo: Path, shards: int) -> None:
  # Distinct seed sequences for training, checkpoint selection and final reporting.
  train = [(directory / f"falls-train-{i}.npz", 8, 103 + i) for i in range(shards)]
  validation = (directory / "validation.npz", 2, 10003)
  test = (directory / "test.npz", 8, 20003)
  with ProcessPoolExecutor(
    max_workers=min(8, shards + 2), mp_context=multiprocessing.get_context("spawn")
  ) as pool:
    jobs = [
      pool.submit(generate, xml, path, n, seed, 3000)
      for path, n, seed in [*train, validation, test]
    ]
    for job in jobs:
      job.result()
  build_training_bank([path for path, _, _ in train], demo, directory / "train.npz")
