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
