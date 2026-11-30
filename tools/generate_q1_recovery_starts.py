"""Build a bank of settled, simulated Q1 starting states for recovery tests."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from prepare_q1_recovery_smoke import XML, floor_clearance

from supermimic.robot import Q1Robot

MODES = {
  "face_up": (1, -np.pi / 2),
  "face_down": (1, np.pi / 2),
  "left_side": (0, -np.pi / 2),
  "right_side": (0, np.pi / 2),
  "folded": (1, -np.pi / 2),
}


def sample_pose(robot: Q1Robot, mode: str, rng: np.random.Generator) -> np.ndarray:
  pose = robot.model.qpos0.copy()
  joints = {name: index + 7 for index, name in enumerate(robot.joint_names)}
  for side in ("left", "right"):
    for joint, upright, folded in (
      ("hip_pitch", -0.2, -2.2),
      ("knee", 0.4, 1.3),
      ("ankle_pitch", -0.15, -0.4),
      ("elbow", 0.5, 0.8),
    ):
      pose[joints[f"{side}_{joint}_joint"]] = folded if mode == "folded" else upright
  limits = robot.joint_limits.numpy()
  pose[7:] = (pose[7:] + rng.normal(0, 0.2, size=22)).clip(limits[:, 0], limits[:, 1])
  axis, angle = MODES[mode]
  primary = np.eye(3)[axis]
  orientation = np.empty(4)
  yaw = np.empty(4)
  mujoco.mju_axisAngle2Quat(orientation, primary, angle + rng.normal(0, 0.1))
  mujoco.mju_axisAngle2Quat(yaw, np.array([0.0, 0.0, 1.0]), rng.uniform(-np.pi, np.pi))
  mujoco.mju_mulQuat(pose[3:7], yaw, orientation)
  pose[2] += 0.015 - floor_clearance(robot.model, pose[None])[0]
  return pose


def final_class(robot: Q1Robot, data: mujoco.MjData) -> str:
  # Torso +X points forward and +Y points to the robot's left.
  torso = data.xmat[robot.model.body("torso_link").id].reshape(3, 3)
  hips = [
    data.qpos[robot.model.joint(f"{side}_hip_pitch_joint").qposadr[0]]
    for side in ("left", "right")
  ]
  if max(hips) < -1.65:
    return "folded"
  x_up, y_up, _ = torso[2]
  if abs(x_up) >= abs(y_up) and abs(x_up) > 0.65:
    return "face_up" if x_up > 0 else "face_down"
  if abs(y_up) > 0.65:
    return "left_side" if y_up < 0 else "right_side"
  return "other"


def ground_contact(robot: Q1Robot, data: mujoco.MjData) -> tuple[list[str], float]:
  support = set()
  penetration = 0.0
  for contact in data.contact:
    body1, body2 = robot.model.geom_bodyid[contact.geom]
    penetration = max(penetration, -float(contact.dist))
    if body1 == 0 or body2 == 0:
      support.add(robot.model.body(int(body1 + body2)).name)
  return sorted(support), penetration


def settle(
  robot: Q1Robot, data: mujoco.MjData, pose: np.ndarray
) -> tuple[list[str], float] | None:
  model = robot.model
  mujoco.mj_resetData(model, data)
  data.qpos[:] = pose
  mujoco.mj_step(model, data, nstep=round(2.0 / model.opt.timestep))
  data.qpos[:2] = 0
  mujoco.mj_forward(model, data)
  support, penetration = ground_contact(robot, data)
  limits = robot.joint_limits.numpy()
  if (
    not np.isfinite(data.qpos).all()
    or not np.isfinite(data.qvel).all()
    or data.time < 1.9
    or data.qpos[2] > 0.25
    or np.linalg.norm(data.qvel[:3]) > 0.08
    or np.linalg.norm(data.qvel[3:6]) > 0.3
    or np.max(np.abs(data.qvel[6:])) > 0.6
    or np.any(data.qpos[7:] < limits[:, 0] - 0.04)
    or np.any(data.qpos[7:] > limits[:, 1] + 0.04)
    or penetration > 0.008
    or not support
  ):
    return None
  return support, penetration


def supported_pose(
  robot: Q1Robot, data: mujoco.MjData, mode: str, rng: np.random.Generator
) -> tuple[list[str], float] | None:
  """Place both feet on the floor near standing or crouched height."""
  model = robot.model
  mujoco.mj_resetData(model, data)
  qpos = data.qpos
  hip, knee = (-0.10, 0.20) if mode == "upright" else (-0.62, 1.18)
  hip, knee = hip + rng.uniform(-0.04, 0.04), knee + rng.uniform(-0.06, 0.06)
  foot_pitch = rng.uniform(-0.025, 0.025)
  for side in ("left", "right"):
    for joint, angle in (
      ("hip_pitch", hip),
      ("knee", knee),
      ("ankle_pitch", foot_pitch - hip - knee),
      ("elbow", rng.uniform(0.05, 0.3)),
    ):
      qpos[model.joint(f"{side}_{joint}_joint").qposadr[0]] = angle
  mujoco.mju_axisAngle2Quat(
    qpos[3:7], np.array([0.0, 0.0, 1.0]), rng.uniform(-np.pi, np.pi)
  )
  qpos[2] -= floor_clearance(model, qpos[None])[0] + 0.001
  mujoco.mj_forward(model, data)
  support, penetration = ground_contact(robot, data)
  expected = {"left_ankle_roll_link", "right_ankle_roll_link"}
  limits = robot.joint_limits.numpy()
  if (
    set(support) != expected
    or penetration > 0.004
    or np.any(qpos[7:] < limits[:, 0])
    or np.any(qpos[7:] > limits[:, 1])
  ):
    return None
  return support, penetration


def generate(
  xml: Path,
  output: Path,
  per_mode: int,
  seed: int,
  attempts: int,
  include_curriculum: bool = False,
) -> None:
  robot = Q1Robot(xml)
  data = mujoco.MjData(robot.model)
  rng = np.random.default_rng(seed)
  positions: list[np.ndarray] = []
  velocities: list[np.ndarray] = []
  labels: list[str] = []
  supports: list[str] = []
  penetrations: list[float] = []
  attempts_by_class: dict[str, int] = {}
  modes = (*MODES, "upright", "crouched") if include_curriculum else tuple(MODES)
  for mode in modes:
    accepted = 0
    for attempt in range(1, attempts + 1):
      if mode in MODES:
        result = settle(robot, data, sample_pose(robot, mode, rng))
        if result is None or final_class(robot, data) != mode:
          continue
      else:
        result = supported_pose(robot, data, mode, rng)
        if result is None:
          continue
      support, penetration = result
      positions.append(data.qpos.copy())
      velocities.append(data.qvel.copy())
      labels.append(mode)
      supports.append(",".join(support))
      penetrations.append(penetration)
      accepted += 1
      if accepted == per_mode:
        attempts_by_class[mode] = attempt
        break
    if accepted != per_mode:
      raise RuntimeError(
        f"Accepted only {accepted}/{per_mode} stable states for {mode}"
      )

  with output.open("xb") as stream:
    np.savez_compressed(
      stream,
      qpos=np.stack(positions),
      qvel=np.stack(velocities),
      pose_class=np.asarray(labels),
      robot_joint_names=np.asarray(robot.joint_names),
      robot_name="q1_v3",
      root_quat_order="wxyz",
      asset_sha256=robot.asset_sha256,
      seed=seed,
      support_links=np.asarray(supports),
      max_penetration_m=np.asarray(penetrations),
    )
  print(
    json.dumps(
      {
        "output": str(output),
        "states": len(labels),
        "per_class": dict.fromkeys(modes, per_mode),
        "attempts_by_class": attempts_by_class,
        "max_penetration_m": max(penetrations),
      }
    )
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--xml", type=Path, default=XML)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--per-mode", type=int, default=8)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument(
    "--attempts", type=int, default=1000, help="Maximum per pose class"
  )
  parser.add_argument(
    "--include-curriculum",
    action="store_true",
    help="Include upright and crouched bilateral-contact anchors",
  )
  args = parser.parse_args()
  if not 1 <= args.per_mode <= args.attempts:
    parser.error("Require 1 <= --per-mode <= --attempts")
  if args.seed < 0:
    parser.error("--seed must be nonnegative")
  if args.output.exists():
    parser.error(f"Output already exists: {args.output}")
  generate(
    args.xml,
    args.output,
    args.per_mode,
    args.seed,
    args.attempts,
    args.include_curriculum,
  )


if __name__ == "__main__":
  main()
