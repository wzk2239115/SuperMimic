"""Protect the likelihood used to train the token router and its continuous experts."""

import torch
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal

from supermimic.recovery_token_actor import Demonstration, FloorActorCritic


def test_router_ppo_scores_the_sampled_mixture_and_runs_one_expert_at_eval():
  torch.manual_seed(4)
  learner = FloorActorCritic(6, 8, 4, 12, fixed_action_std=0.3)
  with torch.no_grad():
    learner.actor.experts.bias.copy_(torch.linspace(-1, 1, 12))
  obs, critic = torch.randn(21, 6), torch.randn(21, 8)
  actions, old_logp, values = learner.act(obs, critic)
  logp, _, new_values = learner.evaluate(obs, critic, actions)
  logits, means = learner.actor(obs)
  independent_check = MixtureSameFamily(
    Categorical(logits=logits), Independent(Normal(means, 0.3), 1)
  )
  torch.testing.assert_close(old_logp, independent_check.log_prob(actions))
  torch.testing.assert_close(old_logp, logp)
  torch.testing.assert_close(values, new_values)
  torch.testing.assert_close(
    learner.deterministic(obs), means[torch.arange(len(obs)), learner.token_ids(obs)]
  )
  logp.mean().backward()
  assert learner.actor.router.weight.grad.abs().sum() > 0
  assert learner.actor.experts.weight.grad.abs().sum() > 0


def test_demo_sampler_balances_short_phases_and_preserves_labels():
  ids = torch.tensor([0, 1, 2, 2, 2, 2, 2])
  demo = Demonstration(
    ids[:, None], ids[:, None], tuple(torch.where(ids == i)[0] for i in range(3)), ""
  )
  obs, acts, labels = demo.sample(17)
  assert labels.bincount().tolist() == [6, 6, 5]
  assert torch.equal(obs.squeeze(-1), labels) and torch.equal(acts, obs)
