"""MuJoCo upright-balance demonstrations to initialize the recovery actor."""

import torch
from torch import Tensor

from supermimic.recovery_env import TARGET_STEP_RAD, RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import normalize_quat, quat_apply, quat_inverse


@torch.no_grad()
def upright_teacher_actions(env: RecoveryEnv, anchor_q: Tensor) -> Tensor:
  """Track an upright standing pose with body tilt/gyro ankle feedback."""
  state = env.simulator.state()
  inverse_rotation = quat_inverse(normalize_quat(state[:, 3:7]))
  gravity = quat_apply(inverse_rotation, env.robot.gravity_direction)
  gyro = quat_apply(inverse_rotation, state[:, 32:35])
  pitch = 1.6 * torch.atan2(gravity[:, 0], -gravity[:, 2]) + 0.05 * gyro[:, 1]
  roll = 1.6 * torch.atan2(-gravity[:, 1], -gravity[:, 2]) + 0.05 * gyro[:, 0]

  target = anchor_q.clone()
  for axis, correction in (("pitch", pitch), ("roll", roll)):
    joints = tuple(
      env.robot.joint_names.index(f"{side}_ankle_{axis}_joint")
      for side in ("left", "right")
    )
    target[:, joints] += correction.clamp(-0.25, 0.25)[:, None]
  lower, upper = env.robot.joint_limits.unbind(dim=-1)
  target.clamp_(lower, upper)

  simulator = env.simulator
  previous_target = (
    env.robot.default_q
    + simulator.context[:, env.robot.context_layout.motor_offset]
    + simulator.action_scale * simulator.last_action
  )
  return ((target - previous_target) / TARGET_STEP_RAD).clamp(-0.99, 0.99).atanh()


def nominal_upright_target(env: RecoveryEnv) -> Tensor:
  """Return the common symmetric standing target in Q1 model order."""
  nominal = env.robot.default_q.clone()
  for side in ("left", "right"):
    for joint, angle in (
      ("hip_pitch", -0.10),
      ("knee", 0.20),
      ("ankle_pitch", -0.10),
      ("elbow", 0.15),
    ):
      nominal[env.robot.joint_names.index(f"{side}_{joint}_joint")] = angle
  return nominal


class BalanceHandoff:
  """Optional evaluation controller for the phase after a safe upright entry."""

  def __init__(self, env: RecoveryEnv):
    self.env = env
    self.active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    self.knees = [
      7 + env.robot.joint_names.index(f"{side}_knee_joint")
      for side in ("left", "right")
    ]
    nominal = nominal_upright_target(env)
    self.anchor = nominal.expand(env.num_envs, -1)

  def action(self, policy_action: Tensor) -> tuple[Tensor, Tensor]:
    state = self.env.simulator.qpos
    height = state[:, 2] / self.env.nominal_height
    upright_cos = 1 - 2 * normalize_quat(state[:, 3:7])[:, 1:3].square().sum(-1)
    ready = (
      (self.env.stand_count > 0)
      & (height >= 0.90)
      & (state[:, self.knees].abs().amax(dim=-1) <= 0.55)
    )
    stable_enough = (
      (height >= 0.78) & (upright_cos >= 0.87) & ~self.env.support_contacts[:, 2]
    )
    self.active = ready | (self.active & stable_enough)
    balance = upright_teacher_actions(self.env, self.anchor)
    return torch.where(self.active[:, None], balance, policy_action), self.active


@torch.no_grad()
def balance_demonstrations(
  env: RecoveryEnv, starts: RecoveryStarts, upright: Tensor, steps: int
) -> tuple[Tensor, Tensor]:
  """Collect actor observations and feasible teacher actions on upright starts."""
  if steps < 1 or upright.ndim != 1 or not upright.numel():
    raise ValueError("Balance demonstrations need upright starts and rollout steps")
  if not (starts.class_ids[upright] == starts.labels.index("upright")).all():
    raise ValueError("Balance demonstrations only support upright starts")
  worlds = torch.arange(env.num_envs, device=env.device)
  initial = upright[worlds % upright.numel()]
  anchor_q = env.start_states[initial, 7:29].clone()
  obs, _ = env.reset(worlds, initial)
  observations = []
  actions = []
  for _ in range(steps):
    action = upright_teacher_actions(env, anchor_q)
    observations.append(obs)
    actions.append(action)
    obs, _, _, standing, timed_out = env.step(action)
    finished = (standing | timed_out).nonzero(as_tuple=True)[0]
    if finished.numel():
      replacement = upright[
        torch.randint(upright.numel(), finished.shape, device=env.device)
      ]
      anchor_q[finished] = env.start_states[replacement, 7:29]
      obs, _ = env.reset(finished, replacement)
  return torch.cat(observations), torch.cat(actions)
