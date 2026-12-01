"""Generate simulated, dynamically validated Q1 two-foot support anchors."""

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.recovery_env import TARGET_STEP_RAD, RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot, normalize_quat, quat_apply, quat_inverse
from supermimic.simulator import pd_gains

XML = Path("assets/q1_v3/xml/q1_v3_mc.xml")
DEPTHS = (0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36)
DEPTH_TOLERANCE_M = 0.024
VALIDATION_STEPS = 100


@dataclass(frozen=True)
class Candidate:
  pose: np.ndarray
  band: int
  pitch: float
  hip: float
  knee: float
  score: float


class SupportModel:
  def __init__(self, robot: Q1Robot):
    self.robot = robot
    self.model = robot.model
    self.data = mujoco.MjData(self.model)
    model = self.model
    floor = np.flatnonzero(
      (model.geom_bodyid == 0) & (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    )
    if len(floor) != 1:
      raise ValueError("Deep support generation needs one flat floor")
    self.floor = int(floor[0])
    feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    interacts = (model.geom_bodyid != 0) & (
      ((model.geom_contype & model.geom_conaffinity[self.floor]) != 0)
      | ((model.geom_conaffinity & model.geom_contype[self.floor]) != 0)
    )
    self.feet = tuple(
      tuple(int(i) for i in np.flatnonzero(interacts & (model.geom_bodyid == f)))
      for f in feet
    )
    self.other = tuple(
      int(i) for i in np.flatnonzero(interacts & ~np.isin(model.geom_bodyid, feet))
    )
    self.markers = tuple(
      i
      for foot in self.feet
      for i in foot
      if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE
    )
    if len(self.markers) != 8 or not all(self.feet) or not self.other:
      raise ValueError("Expected Q1 four sole markers per foot and collision geoms")
    self.joints = {
      name: model.joint(name).qposadr[0] for name in self.robot.joint_names
    }
    self.kp = np.asarray(pd_gains(self.robot.joint_names)[0])
    self.weight = model.body_subtreemass[self.robot.root_id] * abs(model.opt.gravity[2])

  def floor_distance(self, geometry: int) -> float:
    return mujoco.mj_geomDistance(
      self.model, self.data, self.floor, geometry, 10.0, None
    )

  def candidate(self, pitch: float, hip: float, knee: float) -> Candidate | None:
    # Set the ankle to level the sole in the sagittal plane before FK checks.
    ankle = -(pitch + hip + knee)
    if not -0.78 < ankle < 0.43:
      return None
    pose = self.model.qpos0.copy()
    mujoco.mju_axisAngle2Quat(pose[3:7], np.array([0.0, 1.0, 0.0]), pitch)
    for side in ("left", "right"):
      for joint, angle in (
        ("hip_pitch", hip),
        ("knee", knee),
        ("ankle_pitch", ankle),
        ("elbow", 0.15),
      ):
        pose[self.joints[f"{side}_{joint}_joint"]] = angle
    self.data.qpos[:] = pose
    mujoco.mj_kinematics(self.model, self.data)
    distances = [min(self.floor_distance(i) for i in foot) for foot in self.feet]
    ground = min(distances)
    pose[2] -= ground + 0.0003
    if not 0.165 <= pose[2] <= 0.386 or abs(distances[0] - distances[1]) > 0.002:
      return None
    if any(self.floor_distance(i) < ground + 0.002 for i in self.other):
      return None
    mujoco.mj_comPos(self.model, self.data)
    toe_heel = self.data.geom_xpos[list(self.markers), 0]
    heel, toe = toe_heel.min(), toe_heel.max()
    com_x = self.data.subtree_com[self.robot.root_id, 0]
    if not heel + 0.004 < com_x < toe - 0.004:
      return None
    band = min(range(len(DEPTHS)), key=lambda i: abs(pose[2] - DEPTHS[i]))
    score = (
      abs(com_x - 0.5 * (heel + toe))
      + 0.008 * abs(pitch)
      + 0.4 * abs(pose[2] - DEPTHS[band])
    )
    return Candidate(pose, band, pitch, hip, knee, score)

  def gravity_compensated_target(self, pose: np.ndarray) -> np.ndarray:
    """Map symmetric vertical sole loads to actuator torque, then PD offsets."""
    self.data.qpos[:] = pose
    self.data.qvel[:] = 0.0
    mujoco.mj_forward(self.model, self.data)
    markers = self.data.geom_xpos[list(self.markers)]
    heel, toe = markers[:, 0].min(), markers[:, 0].max()
    com_fraction = (self.data.subtree_com[self.robot.root_id, 0] - heel) / (toe - heel)
    toe_markers = markers[:, 0] > 0.5 * (heel + toe)
    loads = self.weight * 0.25 * np.where(toe_markers, com_fraction, 1 - com_fraction)
    torque = self.data.qfrc_bias[6:].copy()
    jacobian = np.zeros((3, self.model.nv))
    for geom, position, load in zip(self.markers, markers, loads, strict=True):
      mujoco.mj_jac(
        self.model,
        self.data,
        jacobian,
        None,
        position,
        int(self.model.geom_bodyid[geom]),
      )
      torque -= jacobian[2, 6:] * load
    limits = self.robot.joint_limits.numpy()
    return np.clip(pose[7:] + torque / self.kp, limits[:, 0], limits[:, 1])


def find_candidates(model: SupportModel, per_band: int, seed: int) -> list[Candidate]:
  buckets: list[list[Candidate]] = [[] for _ in DEPTHS]
  for initial in itertools.product(
    np.arange(-0.65, 1.01, 0.10),
    np.arange(-2.5, -0.40, 0.08),
    np.arange(0.84, 2.45, 0.09),
  ):
    item = model.candidate(*initial)
    if item is not None:
      buckets[item.band].append(item)
  rng = np.random.default_rng(seed)
  selected: list[Candidate] = []
  for i, bucket in enumerate(buckets):
    keep = max(8, 3 * per_band)
    for item in sorted(bucket, key=lambda x: x.score):
      perturb = rng.uniform(-0.003, 0.003, size=3)
      altered = model.candidate(
        item.pitch + perturb[0], item.hip + perturb[1], item.knee + perturb[2]
      )
      if altered is not None and altered.band == i:
        selected.append(altered)
        keep -= 1
      if keep == 0:
        break
  return selected


@torch.no_grad()
def validate(
  model: SupportModel, candidates: list[Candidate]
) -> tuple[torch.Tensor, ...]:
  # Keep a small fixed range of feedback gains. Candidates still need to pass
  # the actual torque-limited MuJoCo control loop and continuous contact checks.
  robot = model.robot
  nposes = len(candidates)
  ids = torch.arange(2 * nposes)
  state = torch.zeros((len(ids), robot.state_dim))
  state[:, :29] = torch.as_tensor(np.stack([c.pose for c in candidates])).repeat(2, 1)
  target = torch.as_tensor(
    np.stack([model.gravity_compensated_target(c.pose) for c in candidates]),
    dtype=torch.float32,
  ).repeat(2, 1)
  gains = torch.tensor([0.8, 1.6]).repeat_interleave(nposes)
  pitch = torch.tensor([c.pitch for c in candidates], dtype=torch.float32).repeat(2)
  depths = torch.tensor([DEPTHS[c.band] for c in candidates]).repeat(2)
  bank = RecoveryStarts(state, ("low_support",), torch.zeros_like(ids))
  env = RecoveryEnv(robot, bank, len(ids), "cpu")
  env.reset(ids, ids)
  simulator = env.simulator
  simulator.last_action.copy_((target - robot.default_q) / simulator.action_scale)
  ankle = {
    axis: [model.joints[f"{side}_ankle_{axis}_joint"] - 7 for side in ("left", "right")]
    for axis in ("pitch", "roll")
  }
  lo, hi = robot.joint_limits.T
  hold = torch.zeros_like(ids)
  support = simulator.state()
  for _ in range(180):
    inverse = quat_inverse(normalize_quat(support[:, 3:7]))
    gravity = quat_apply(inverse, robot.gravity_direction)
    gyro = quat_apply(inverse, support[:, 32:35])
    error_pitch = torch.atan2(gravity[:, 0], -gravity[:, 2]) - pitch
    error_roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
    stabilized = target.clone()
    for axis, error, speed in (
      ("pitch", error_pitch, gyro[:, 1]),
      ("roll", error_roll, gyro[:, 0]),
    ):
      stabilized[:, ankle[axis]] += (gains * error + 0.05 * speed).clamp(-0.25, 0.25)[
        :, None
      ]
    stabilized.clamp_(lo, hi)
    previous = robot.default_q + simulator.action_scale * simulator.last_action
    action = ((stabilized - previous) / TARGET_STEP_RAD).clamp(-0.99, 0.99).atanh()
    env.step(action)
    support = simulator.state()
    contacts = env.support_contacts
    valid = (
      ((support[:, 2] - depths).abs() < DEPTH_TOLERANCE_M)
      & contacts[:, :2].all(dim=-1)
      & ~contacts[:, 2]
      & (support[:, 29:32].norm(dim=-1) <= 0.18)
      & (support[:, 32:35].norm(dim=-1) <= 0.40)
      & (support[:, 35:57].abs().amax(dim=-1) <= 0.80)
    )
    hold = torch.where(valid, hold + 1, 0)
  applied = robot.default_q + simulator.action_scale * support[:, 57:79]
  return support, applied, hold, gains, pitch, target


def generate(xml: Path, output: Path, per_band: int, seed: int) -> None:
  if per_band < 1:
    raise ValueError("Generate at least one start per band")
  if output.exists():
    raise FileExistsError(output)
  torch.set_num_threads(2)
  torch.manual_seed(seed)
  robot = Q1Robot(xml)
  geometry = SupportModel(robot)
  candidates = find_candidates(geometry, per_band, seed)
  if not candidates:
    raise RuntimeError("No Q1 candidate has geometrically plausible support")
  state, applied, hold, gains, pitch, base_target = validate(geometry, candidates)
  indices: list[int] = []
  bands: list[float] = []
  for band, height in enumerate(DEPTHS):
    kept: set[int] = set()
    for i in hold.argsort(descending=True, stable=True).tolist():
      candidate = i % len(candidates)
      if (
        candidates[candidate].band != band
        or int(hold[i]) < VALIDATION_STEPS
        or candidate in kept
      ):
        continue
      indices.append(i)
      bands.append(height)
      kept.add(candidate)
      if len(kept) == per_band:
        break
    if len(kept) != per_band:
      raise RuntimeError(
        f"Validated {len(kept)}/{per_band} distinct starts in {height:.2f} m band"
      )
  final = state[indices].clone()
  # State stores world angular velocity, but RecoveryStarts loads native
  # MuJoCo qvel. Convert it and center each start in the horizontal plane.
  final[:, :2] = 0
  local_angular = quat_apply(quat_inverse(final[:, 3:7]), final[:, 32:35])
  raw_qvel = torch.cat((final[:, 29:32], local_angular, final[:, 35:57]), dim=-1)
  with output.open("xb") as file:
    np.savez_compressed(
      file,
      qpos=final[:, :29].numpy(),
      qvel=raw_qvel.numpy(),
      pose_class=np.full(len(indices), "low_support"),
      robot_joint_names=np.asarray(robot.joint_names),
      robot_name="q1_v3",
      root_quat_order="wxyz",
      asset_sha256=robot.asset_sha256,
      seed=seed,
      depth_band_m=np.asarray(bands, dtype=np.float32),
      hold_steps=hold[indices].numpy(),
      joint_target_rad=applied[indices].numpy(),
      balance_target_rad=base_target[indices].numpy(),
      balance_pitch_ref_rad=pitch[indices].numpy(),
      balance_gain=gains[indices].numpy(),
    )
  print(
    json.dumps(
      {
        "output": str(output),
        "states": len(indices),
        "min_hold_steps": int(hold[indices].min()),
        "depth_bands_m": list(DEPTHS),
        "min_pelvis_height_m": float(final[:, 2].min()),
        "max_pelvis_height_m": float(final[:, 2].max()),
      }
    )
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--xml", type=Path, default=XML)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--seed", type=int, default=7)
  parser.add_argument("--per-band", type=int, default=2)
  args = parser.parse_args()
  generate(args.xml, args.output, args.per_band, args.seed)


if __name__ == "__main__":
  main()
