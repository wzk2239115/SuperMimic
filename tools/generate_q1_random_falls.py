"""Generate a reproducible bank of distinct, gravity-settled Q1 falls."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from numpy.typing import NDArray
from prepare_q1_recovery_smoke import XML, floor_clearance

from supermimic.robot import Q1Robot

MODES = ("face_up", "face_down", "left_side", "right_side", "folded", "other")
ROTATION_AXES = {
  "face_up": (0.0, -1.0, 0.0),
  "face_down": (0.0, 1.0, 0.0),
  "left_side": (-1.0, 0.0, 0.0),
  "right_side": (1.0, 0.0, 0.0),
  "folded": (0.0, -1.0, 0.0),
}
MAX_PENETRATION_M = 0.008
JOINT_LIMIT_TOLERANCE_RAD = 0.025
CARDINAL_ALIGNMENT = 0.88


@dataclass(frozen=True)
class Fall:
  qpos: NDArray[np.float64]
  qvel: NDArray[np.float64]
  torso_up: NDArray[np.float64]
  mode: str
  support: tuple[str, ...]
  penetration_m: float
  proposal: str
  settled_seconds: float


class FallSampler:
  def __init__(self, robot: Q1Robot):
    self.model = robot.model
    self.data = mujoco.MjData(self.model)
    self.torso = self.model.body("torso_link").id
    floor = (self.model.geom_bodyid == 0) & (
      self.model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    )
    (self.floor,) = np.flatnonzero(floor)
    self.feet = frozenset(f"{side}_ankle_roll_link" for side in ("left", "right"))
    self.joints = {name: index for index, name in enumerate(robot.joint_names)}
    self.hips = [self.joints[f"{side}_hip_pitch_joint"] for side in ("left", "right")]
    self.lower, self.upper = robot.joint_limits.numpy().astype(np.float64).T
    self.width = self.upper - self.lower
    self.anchor = self.model.qpos0[7:].copy()
    for side in ("left", "right"):
      for joint, angle in (
        ("hip_pitch", -0.45),
        ("knee", 0.75),
        ("ankle_pitch", -0.2),
        ("shoulder_pitch", -0.25),
        ("elbow", 0.7),
      ):
        self.anchor[self.joints[f"{side}_{joint}_joint"]] = angle
    self.groups = [
      [
        index
        for name, index in self.joints.items()
        if name.startswith(side) and name.split("_")[1] in limb
      ]
      for side in ("left", "right")
      for limb in ({"hip", "knee", "ankle"}, {"shoulder", "elbow"})
    ]

  def proposal(self, mode: str, rng: np.random.Generator) -> tuple[NDArray, str]:
    pose = self.model.qpos0.copy()
    # One quarter of proposals sample all of SO(3), with the others biased
    # toward the requested bin. Classification happens after contact and settling.
    global_orientation = rng.random() < 0.25
    if global_orientation:
      orientation = rng.normal(size=4)
      pose[3:7] = orientation / np.linalg.norm(orientation)
    else:
      if mode == "other":
        angle = rng.uniform(0.55, 1.02) + rng.integers(4) * np.pi / 2
        axis = np.array([np.cos(angle), np.sin(angle), 0.0])
      else:
        axis = np.asarray(ROTATION_AXES[mode])
      tilt = np.empty(4)
      yaw = np.empty(4)
      mujoco.mju_axisAngle2Quat(tilt, axis, rng.uniform(1.07, 2.05))
      mujoco.mju_axisAngle2Quat(
        yaw, np.array([0.0, 0.0, 1.0]), rng.uniform(-np.pi, np.pi)
      )
      mujoco.mju_mulQuat(pose[3:7], yaw, tilt)

    center = self.anchor.copy()
    if mode == "folded":
      for side in ("left", "right"):
        center[self.joints[f"{side}_hip_pitch_joint"]] = rng.uniform(-2.85, -1.95)
        center[self.joints[f"{side}_knee_joint"]] = rng.uniform(0.4, 2.15)
    angles = center + rng.normal(size=22) * self.width * rng.uniform(0.08, 0.22)
    for group in self.groups:
      if rng.random() < 0.42:
        angles[group] = rng.uniform(self.lower[group], self.upper[group])
    if mode == "folded":
      angles[self.hips] = center[self.hips] + rng.uniform(-0.18, 0.18, size=2)
    pose[7:] = angles.clip(self.lower, self.upper)
    pose[2] += rng.uniform(0.015, 0.07) - floor_clearance(self.model, pose[None])[0]
    return (
      pose,
      "global_orientation" if global_orientation else "stratified_orientation",
    )

  def settle(self, pose: NDArray, proposal: str) -> Fall | None:
    model, data = self.model, self.data
    mujoco.mj_resetData(model, data)
    data.qpos[:] = pose
    mujoco.mj_fwdPosition(model, data)
    # Do not drop a pose with severe pre-existing body interpenetration.
    if any(c.dist < -0.035 and self.floor not in c.geom for c in data.contact):
      return None

    for seconds in (1.2, 2.0, 3.0, 4.0):
      remaining = round((seconds - data.time) / model.opt.timestep)
      mujoco.mj_step(model, data, nstep=remaining)
      if (
        data.time < seconds - 2 * model.opt.timestep
        or not np.isfinite(data.qpos).all()
        or not np.isfinite(data.qvel).all()
      ):
        return None
      if not self.is_still():
        continue
      start = data.qpos.copy()
      mujoco.mj_step(model, data, nstep=round(0.25 / model.opt.timestep))
      if (
        self.is_still()
        and np.linalg.norm(data.qpos[:3] - start[:3]) <= 0.01
        and abs(data.qpos[3:7] @ start[3:7]) >= 0.999
        and np.abs(data.qpos[7:] - start[7:]).max() <= 0.07
      ):
        break
    else:
      return None

    # Preserve measured velocities and orientation after the settling check.
    # Moving XY to the origin preserves contacts on the unbounded flat plane.
    data.qpos[:2] = 0.0
    mujoco.mj_forward(model, data)
    torso_up = data.xmat[self.torso].reshape(3, 3)[2].copy()
    if (
      data.qpos[2] > 0.25
      or torso_up[2] > 0.72
      or np.any(data.qpos[7:] < self.lower - JOINT_LIMIT_TOLERANCE_RAD)
      or np.any(data.qpos[7:] > self.upper + JOINT_LIMIT_TOLERANCE_RAD)
    ):
      return None

    penetration = 0.0
    support = set()
    for c in data.contact:
      penetration = max(penetration, -float(c.dist))
      first, second = c.geom
      if c.efc_address >= 0 and self.floor in c.geom:
        ground_geom = second if first == self.floor else first
        support.add(model.body(int(model.geom_bodyid[ground_geom])).name)
    if penetration > MAX_PENETRATION_M or not support.difference(self.feet):
      return None

    x_up, y_up, _ = torso_up
    if np.all(data.qpos[7:][self.hips] < -1.65):
      mode = "folded"
    elif abs(x_up) >= abs(y_up) and abs(x_up) >= CARDINAL_ALIGNMENT:
      mode = "face_up" if x_up > 0 else "face_down"
    elif abs(y_up) >= CARDINAL_ALIGNMENT:
      mode = "left_side" if y_up < 0 else "right_side"
    else:
      mode = "other"
    return Fall(
      data.qpos.copy(),
      data.qvel.copy(),
      torso_up,
      mode,
      tuple(sorted(support)),
      penetration,
      proposal,
      float(data.time),
    )

  def is_still(self) -> bool:
    velocity = self.data.qvel
    return bool(
      np.linalg.norm(velocity[:3]) <= 0.06
      and np.linalg.norm(velocity[3:6]) <= 0.22
      and np.abs(velocity[6:]).max() <= 0.45
    )

  def is_duplicate(self, candidate: Fall, accepted: list[Fall]) -> bool:
    for pose in accepted:
      joint_gap = (candidate.qpos[7:] - pose.qpos[7:]) / self.width
      if (
        np.mean(joint_gap**2) < 0.065**2 and candidate.torso_up @ pose.torso_up > 0.985
      ):
        return True
    return False


def generate(
  xml: Path, output: Path, per_mode: int, seed: int, attempts: int, *, progress=False
) -> None:
  robot = Q1Robot(xml)
  sampler = FallSampler(robot)
  falls: list[Fall] = []
  attempts_by_class = {}
  for mode, child_seed in zip(
    MODES, np.random.SeedSequence(seed).spawn(len(MODES)), strict=True
  ):
    rng = np.random.default_rng(child_seed)
    accepted: list[Fall] = []
    for trial in range(1, attempts + 1):
      pose, proposal = sampler.proposal(mode, rng)
      candidate = sampler.settle(pose, proposal)
      if (
        candidate is None
        or candidate.mode != mode
        or sampler.is_duplicate(candidate, accepted)
      ):
        continue
      accepted.append(candidate)
      if len(accepted) == per_mode:
        attempts_by_class[mode] = trial
        break
    if len(accepted) != per_mode:
      raise RuntimeError(
        f"{mode}: settled {len(accepted)}/{per_mode} distinct falls "
        f"within {attempts} attempts"
      )
    falls.extend(accepted)
    if progress:
      print(
        f"{output.name} 已生成 {len(falls)}/{len(MODES) * per_mode}，{mode} 已完成。",
        flush=True,
      )

  qpos = np.stack([fall.qpos for fall in falls])
  qvel = np.stack([fall.qvel for fall in falls])
  penetration = np.asarray([fall.penetration_m for fall in falls])
  support = np.asarray([",".join(fall.support) for fall in falls])
  proposals = np.asarray([fall.proposal for fall in falls])
  classes = np.asarray([fall.mode for fall in falls])
  torso_up = np.stack([fall.torso_up for fall in falls])
  report = {
    "states": len(falls),
    "per_class": dict(Counter(classes.tolist())),
    "attempts_by_class": attempts_by_class,
    "unique_ground_support_sets": len(set(support.tolist())),
    "unique_support_sets_by_class": {
      mode: len(set(support[classes == mode].tolist())) for mode in MODES
    },
    "orientation_proposal_counts": dict(Counter(proposals.tolist())),
    "max_penetration_m": float(penetration.max()),
  }

  with output.open("xb") as stream:
    np.savez_compressed(
      stream,
      qpos=qpos,
      qvel=qvel,
      pose_class=classes,
      robot_joint_names=np.asarray(robot.joint_names),
      robot_name="q1_v3",
      root_quat_order="wxyz",
      asset_sha256=robot.asset_sha256,
      seed=seed,
      diversity_report=np.asarray(json.dumps(report)),
      support_links=support,
      max_penetration_m=penetration,
      torso_up_in_body=torso_up,
      orientation_proposal=proposals,
      settled_seconds=np.asarray([fall.settled_seconds for fall in falls]),
    )

  print(json.dumps({"output": str(output), **report}))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--xml", type=Path, default=XML)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--per-mode", type=int, default=8)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--attempts", type=int, default=1000, help="Maximum per class")
  args = parser.parse_args()
  if not 1 <= args.per_mode <= args.attempts:
    parser.error("Require 1 <= --per-mode <= --attempts")
  if args.seed < 0:
    parser.error("--seed must be nonnegative")
  if args.output.exists():
    parser.error(f"Output already exists: {args.output}")
  generate(args.xml, args.output, args.per_mode, args.seed, args.attempts)


if __name__ == "__main__":
  main()
