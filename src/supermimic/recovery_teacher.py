"""Simulation teacher for rising from a supported crouch and holding balance."""

import torch
from torch import Tensor

from supermimic.recovery_balance import nominal_upright_target, upright_teacher_actions
from supermimic.recovery_env import RecoveryEnv

RISE_STEPS = 38


@torch.no_grad()
def recovery_teacher_actions(
  env: RecoveryEnv,
  anchor_q: Tensor,
  rising: Tensor,
  *,
  nominal_target: Tensor | None = None,
) -> Tensor:
  """Rise from known bilateral support when rising, or hold the reset anchor."""
  expected = (env.num_envs, env.action_dim)
  if anchor_q.shape != expected or rising.shape != (env.num_envs,):
    raise ValueError("Recovery teacher needs one anchor and rise flag per world")
  if rising.dtype != torch.bool:
    raise ValueError("Recovery teacher rise flags must be Boolean")
  if nominal_target is None:
    nominal_target = nominal_upright_target(env)
  progress = (env.episode_age / RISE_STEPS).clamp(0.0, 1.0)
  fraction = (progress.square() * (3.0 - 2.0 * progress) * rising)[:, None]
  target = torch.lerp(anchor_q, nominal_target, fraction)
  return upright_teacher_actions(env, target)
