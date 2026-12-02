"""Choose a verified Q1 floor prefix from the observed reset pose."""

from pathlib import Path

import numpy as np


def floor_pose(qpos):
  """A yaw- and translation-invariant metric for two settled, face-up poses."""
  q = np.asarray(qpos, dtype=np.float64)
  if q.shape != (29,) or not np.isfinite(q).all():
    raise ValueError("Expected one finite Q1 free-base pose with 22 joints")
  quat = q[3:7]
  norm = np.linalg.norm(quat)
  if not np.isclose(norm, 1.0, atol=1e-4):
    raise ValueError("Invalid Q1 base orientation")
  w, x, y, z = quat / norm
  gravity = [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
  # Roughly equal distance for 3 cm of pelvis motion, 0.12 rad of tilt, or
  # 0.12 rad RMS across the joints. Global floor position and yaw never enter.
  return np.r_[q[2] / 0.03, np.asarray(gravity) / 0.12, q[7:] / (0.12 * np.sqrt(22))]


def choose_floor_demo(
  starts_path: Path,
  index: int,
  source_demo: Path,
  second_demo: Path,
  reference_mode: str,
) -> Path:
  if reference_mode == "original":
    return source_demo
  if reference_mode != "nearest":
    raise ValueError(f"Unknown floor reference selection: {reference_mode}")
  return nearest_floor_demo(starts_path, index, (source_demo, second_demo))


def nearest_floor_demo(starts_path: Path, index: int, candidates) -> Path:
  with np.load(starts_path, allow_pickle=False) as bank:
    pose = floor_pose(bank["qpos"][index])

  def distance(path):
    with np.load(path, allow_pickle=False) as demonstration:
      return np.linalg.norm(floor_pose(demonstration["qpos"][0]) - pose)

  return min(candidates, key=distance)
