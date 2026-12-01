"""Regression coverage for the recovery actor's exploration distribution."""

import math

import pytest
import torch

from supermimic.recovery_ppo import ActorCritic


def test_fixed_action_std_preserves_checkpoint_and_ppo_distribution():
  old = ActorCritic(4, 5, 3, hidden=8)
  model = ActorCritic(4, 5, 3, hidden=8, fixed_action_std=0.05)
  assert old.state_dict().keys() == model.state_dict().keys()
  model.load_state_dict(old.state_dict())
  assert old.log_std.requires_grad and not model.log_std.requires_grad

  obs = torch.ones(4096, 4)
  privileged = torch.ones(4096, 5)
  torch.manual_seed(401)
  actions, sampled_log_prob, _ = model.act(obs, privileged)
  log_prob, entropy, _ = model.evaluate(obs, privileged, actions)

  residual = actions - model.deterministic(obs)
  torch.testing.assert_close(
    residual.std(dim=0), torch.full((3,), 0.05), atol=0.002, rtol=0
  )
  torch.testing.assert_close(log_prob, sampled_log_prob)
  expected_entropy = 3 * (math.log(0.05) + 0.5 * (1 + math.log(2 * math.pi)))
  torch.testing.assert_close(entropy, torch.full_like(entropy, expected_entropy))
  (-log_prob.mean()).backward()
  assert model.log_std.grad is None
  assert model.actor[-1].weight.grad is not None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.0, -0.05])
def test_fixed_action_std_rejects_invalid_values(value: float):
  with pytest.raises(ValueError, match="finite and positive"):
    ActorCritic(4, 5, 3, fixed_action_std=value)
