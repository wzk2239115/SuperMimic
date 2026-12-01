"""Simulation objective and handoff gate for a supported Q1 crouch."""

import torch
from torch import Tensor

from supermimic.recovery_env import RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot, normalize_quat, quat_apply, quat_mul

CROUCH_HEIGHT_M = 0.38
CROUCH_KNEE_RAD = 1.18


def _crouch_features(env: RecoveryEnv, state: Tensor) -> tuple[Tensor, Tensor, Tensor]:
  robot = env.robot
  knees = [
    7 + robot.joint_names.index(f"{side}_knee_joint") for side in ("left", "right")
  ]
  torso = normalize_quat(state[:, 3:7])
  # Q1's torso chain is pelvis, waist roll link, then torso/waist yaw.
  # Evaluate only those rotations; full-link FK is unnecessary for this gate.
  for name in ("waist_roll_joint", "waist_yaw_joint"):
    joint = robot.model.joint(name).id
    body = int(robot.model.jnt_bodyid[joint])
    joint_index = robot.qindexes[joint]
    half = 0.5 * (state[:, 7 + joint_index, None] - robot.default_q[joint_index])
    joint_rotation = torch.cat((half.cos(), half.sin() * robot.joint_axis[joint]), -1)
    torso = quat_mul(
      quat_mul(torso, robot.body_quat[body].expand_as(torso)), joint_rotation
    )
  upright = 1 - 2 * torso[:, 1:3].square().sum(dim=-1)
  return state[:, 2], upright, state[:, knees]


def supported_crouch(env: RecoveryEnv, state: Tensor) -> Tensor:
  """Return worlds in the validated, bilateral-support crouch basin.

  Contact flags must describe the supplied state. The caller counts consecutive
  frames to reject brief crossings before allowing the handoff.
  """
  height, upright, knees = _crouch_features(env, state)
  return (
    (height >= 0.35)
    & (height <= 0.40)
    & (upright >= 0.94)
    & ((knees >= 0.90) & (knees <= 1.45)).all(dim=-1)
    & (state[:, 29:32].norm(dim=-1) <= 0.18)
    & (state[:, 32:35].norm(dim=-1) <= 0.40)
    & (state[:, 35:57].abs().amax(dim=-1) <= 0.80)
    & env.support_contacts[:, :2].all(dim=-1)
    & ~env.support_contacts[:, 2]
  )


class CrouchRecoveryEnv(RecoveryEnv):
  """Keep RecoveryEnv dynamics and counters with crouch as the terminal goal."""

  def __init__(
    self,
    robot: Q1Robot,
    starts: RecoveryStarts,
    num_envs: int,
    device: str,
    episode_steps: int = 500,
    stand_steps: int = 100,
    randomize: bool = False,
    *,
    balance_weight: float = 0.0,
  ):
    if not 0.0 <= balance_weight <= 1.0:
      raise ValueError("Crouch balance weight must be in [0,1]")
    super().__init__(
      robot, starts, num_envs, device, episode_steps, stand_steps, randomize
    )
    self.balance_weight = balance_weight
    if balance_weight:
      mass = torch.tensor(robot.model.body_mass, device=device, dtype=torch.float32)
      self.mass_fraction = mass / mass.sum()
      self.local_com = torch.tensor(
        robot.model.body_ipos, device=device, dtype=torch.float32
      )
      self.foot_ids = [
        robot.model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")
      ]
      # Midpoint of Q1's four sphere collision markers in each sole frame.
      self.local_sole_center = torch.tensor([0.0225, 0.0, -0.0391], device=device)

  def _balance_score(self, state: Tensor) -> Tensor:
    position, rotation, velocity, angular_velocity = self.robot.kinematics(state)
    inertial_offset = quat_apply(rotation, self.local_com)
    mass = self.mass_fraction[:, None]
    com = ((position + inertial_offset) * mass).sum(dim=1)
    com_velocity = (
      (velocity + torch.linalg.cross(angular_velocity, inertial_offset)) * mass
    ).sum(dim=1)
    feet = position[:, self.foot_ids] + quat_apply(
      rotation[:, self.foot_ids], self.local_sole_center
    )
    midpoint = feet.mean(dim=1)
    height = (com[:, 2] - midpoint[:, 2]).clamp(min=0.05)
    capture = com[:, :2] + com_velocity[:, :2] * (height / 9.81).sqrt()[:, None]
    # Smooth midpoint guidance. Actual contact constraints still decide success.
    return (1 + ((capture - midpoint[:, :2]) / 0.08).square().sum(dim=-1)).reciprocal()

  def _is_standing(self, state: Tensor) -> Tensor:
    return supported_crouch(self, state)

  def _stand_potential(self, state: Tensor) -> Tensor:
    height, upright, knees = _crouch_features(self, state)
    height_score = (1 - ((height - CROUCH_HEIGHT_M) / CROUCH_HEIGHT_M).square()).clamp(
      0, 1
    )
    upright_score = ((1 + upright) * 0.5).clamp(0, 1)
    knee_error = ((knees - CROUCH_KNEE_RAD) / CROUCH_KNEE_RAD).square().mean(dim=-1)
    knee_score = (1 - knee_error).clamp(0, 1)
    posture = 0.50 * height_score + 0.30 * upright_score + 0.20 * knee_score
    if not self.balance_weight:
      return posture
    balance = self._balance_score(state)
    return (1 - self.balance_weight) * posture + self.balance_weight * balance
