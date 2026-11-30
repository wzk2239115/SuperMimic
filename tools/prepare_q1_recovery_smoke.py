"""Extract named LaFAN recovery windows for an A6000 pipeline smoke test."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from supermimic.data import load_q1_qpos
from supermimic.robot import Q1Robot

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "datasets/train_50hz/motion_lafan"
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"
DEFAULT_OUTPUT = ROOT / "logs/q1-recovery-smoke-references"
WINDOWS = (
  ("complex_motion/fallAndGetUp1_subject1", 5724, 6003),
  ("complex_motion/fallAndGetUp1_subject5", 6495, 6720),
  ("singularity/fallAndGetUp1_subject4", 8006, 8347),
)


def floor_clearance(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
  """Minimum signed ground clearance over all floor-compatible collision geoms."""
  floors = np.flatnonzero(
    (model.geom_bodyid == 0) & (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
  )
  if len(floors) != 1:
    raise ValueError("Expected a single world floor plane")
  (floor,) = floors
  colliders = np.flatnonzero(
    (model.geom_bodyid != 0)
    & (
      (model.geom_contype & model.geom_conaffinity[floor])
      | (model.geom_conaffinity & model.geom_contype[floor])
    )
  )
  if not len(colliders):
    raise ValueError("Q1 model has no floor-compatible collision geometry")
  data = mujoco.MjData(model)
  gaps = []
  for pose in qpos:
    data.qpos[:] = pose
    mujoco.mj_kinematics(model, data)
    gaps.append(
      min(
        mujoco.mj_geomDistance(model, data, int(floor), int(geom), 10.0, None)
        for geom in colliders
      )
    )
  return np.asarray(gaps)


def prepare(output: Path) -> None:
  robot = Q1Robot(XML)
  clips = []
  for stem, start, stop in WINDOWS:
    path = CORPUS / f"{stem}.npz"
    source = load_q1_qpos(path, robot)
    if len(source) < stop:
      raise ValueError(f"{path}: selected window exceeds source frame count")
    motion = source[start:stop].copy()
    gaps = floor_clearance(robot.model, motion)
    # Keep articulated poses and only lift the root to avoid deep floor penetration.
    lift = np.maximum(0, -gaps)
    smooth = np.convolve(np.pad(lift, 1, mode="edge"), (0.25, 0.5, 0.25), mode="valid")
    lift = np.maximum(lift, smooth)
    motion[:, 2] += lift
    corrected = floor_clearance(robot.model, motion)
    if not np.isfinite(corrected).all() or corrected.min() < -1e-4:
      raise ValueError(f"Ground clearance correction failed for {path}")
    clips.append(
      (
        motion,
        {
          "source": str(path.relative_to(ROOT)),
          "output": f"{path.stem}_{start}_{stop}.npz",
          "start_frame": start,
          "stop_frame_exclusive": stop,
          "frames": len(motion),
          "minimum_original_floor_clearance_m": float(gaps.min()),
          "minimum_corrected_floor_clearance_m": float(corrected.min()),
          "maximum_root_lift_m": float(lift.max()),
        },
      )
    )

  output.mkdir(parents=True, exist_ok=False)
  for motion, row in clips:
    np.savez_compressed(
      output / str(row["output"]),
      qpos=motion.astype(np.float32),
      robot_joint_names=np.asarray(robot.joint_names),
      robot_name="q1_v3",
      root_quat_order="wxyz",
      fps=50.0,
    )
  report = {
    "scope": "Static floor clearance only. For pipeline smoke; contact and two-second standing are unverified.",
    "clips": [row for _, row in clips],
  }
  (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps(report))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  prepare(parser.parse_args().output)


if __name__ == "__main__":
  main()
