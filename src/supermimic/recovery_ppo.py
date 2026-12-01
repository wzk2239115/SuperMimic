"""Actor, advantage estimation, and PPO updates for Q1 recovery."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from supermimic.distributed import Distributed
from supermimic.models import mlp


class ActorCritic(nn.Module):
  """Proprioceptive actor and a critic that can use simulator-only state."""

  _fixed_log_std: Tensor | None

  def __init__(
    self,
    obs_dim: int,
    privileged_dim: int,
    action_dim: int,
    hidden: int = 128,
    *,
    fixed_action_std: float | None = None,
  ):
    super().__init__()
    if min(obs_dim, privileged_dim, action_dim, hidden) < 1:
      raise ValueError("Actor and critic dimensions must be positive")
    if fixed_action_std is not None and (
      not math.isfinite(fixed_action_std) or fixed_action_std <= 0.0
    ):
      raise ValueError("Fixed action standard deviation must be finite and positive")
    self.actor = mlp(obs_dim, (hidden, hidden), action_dim)
    self.critic = mlp(privileged_dim, (hidden, hidden), 1)
    # Keep the learned parameter in old model and optimizer checkpoints.
    self.log_std = nn.Parameter(
      torch.full((action_dim,), -1.6), requires_grad=fixed_action_std is None
    )
    self.register_buffer(
      "_fixed_log_std",
      torch.full((action_dim,), math.log(fixed_action_std))
      if fixed_action_std is not None
      else None,
      persistent=False,
    )
    final_layer = self.actor[-1]
    assert isinstance(final_layer, nn.Linear)
    nn.init.orthogonal_(final_layer.weight, gain=0.01)
    nn.init.zeros_(final_layer.bias)

  def deterministic(self, obs: Tensor) -> Tensor:
    return self.actor(obs)

  def value(self, privileged: Tensor) -> Tensor:
    return self.critic(privileged).squeeze(-1)

  def _log_prob(self, standardized: Tensor, log_std: Tensor) -> Tensor:
    return (-0.5 * standardized.square() - log_std - 0.5 * math.log(2 * math.pi)).sum(
      dim=-1
    )

  def _action_log_std(self) -> Tensor:
    if self._fixed_log_std is not None:
      return self._fixed_log_std
    return self.log_std.clamp(-5.0, 2.0)

  @torch.no_grad()
  def act(self, obs: Tensor, privileged: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    mean = self.deterministic(obs)
    log_std = self._action_log_std()
    standardized = torch.randn_like(mean)
    action = mean + log_std.exp() * standardized
    return action, self._log_prob(standardized, log_std), self.value(privileged)

  def evaluate(
    self, obs: Tensor, privileged: Tensor, actions: Tensor
  ) -> tuple[Tensor, Tensor, Tensor]:
    mean = self.deterministic(obs)
    log_std = self._action_log_std()
    standardized = (actions - mean) * (-log_std).exp()
    entropy = (log_std + 0.5 * (1.0 + math.log(2 * math.pi))).sum()
    return (
      self._log_prob(standardized, log_std),
      entropy.expand_as(mean[..., 0]),
      self.value(privileged),
    )


@torch.no_grad()
def compute_gae(
  rewards: Tensor,
  values: Tensor,
  next_values: Tensor,
  dones: Tensor,
  terminated: Tensor,
  *,
  gamma: float = 0.99,
  lam: float = 0.95,
) -> tuple[Tensor, Tensor]:
  """Compute [time, environment] GAE without carrying it across resets.

  Supply next_values from the actual step result before any environment reset.
  Time limits bootstrap this value; terminals use zero instead.
  """
  if (
    rewards.ndim != 2
    or rewards.numel() == 0
    or any(x.shape != rewards.shape for x in (values, next_values, dones, terminated))
  ):
    raise ValueError("GAE inputs must share non-empty [time, environment] shape")
  if not 0.0 <= gamma <= 1.0 or not 0.0 <= lam <= 1.0:
    raise ValueError("GAE discount and lambda must be in [0, 1]")
  terminated = terminated.bool()
  continuation = ~(dones.bool() | terminated)
  deltas = rewards + gamma * next_values.masked_fill(terminated, 0.0) - values
  advantages = torch.empty_like(deltas)
  carry = torch.zeros_like(deltas[0])
  for t in range(len(deltas) - 1, -1, -1):
    carry = deltas[t] + gamma * lam * carry.masked_fill(~continuation[t], 0.0)
    advantages[t] = carry
  return advantages, advantages + values


@dataclass(frozen=True)
class RolloutBatch:
  observations: Tensor
  privileged: Tensor
  actions: Tensor
  log_probs: Tensor
  values: Tensor
  advantages: Tensor
  returns: Tensor


def update_ppo(
  model: ActorCritic,
  optimizer: torch.optim.Optimizer,
  batch: RolloutBatch,
  group: Distributed,
  *,
  epochs: int = 3,
  minibatches: int = 4,
  clip_ratio: float = 0.2,
  value_coefficient: float = 0.5,
  entropy_coefficient: float = 0.005,
  max_grad_norm: float = 1.0,
  imitation_loss: Callable[[], Tensor] | None = None,
  imitation_weight: float = 0.0,
) -> dict[str, float]:
  """Optimize identical-size rollouts on all ranks and average their metrics."""
  if epochs < 1 or minibatches < 1:
    raise ValueError("PPO epochs and minibatches must be positive")
  if (
    not 0.0 < clip_ratio < 1.0
    or not math.isfinite(max_grad_norm)
    or max_grad_norm <= 0.0
  ):
    raise ValueError("PPO clipping and gradient norm bounds must be positive")
  if any(
    not math.isfinite(value) or value < 0.0
    for value in (value_coefficient, entropy_coefficient, imitation_weight)
  ):
    raise ValueError("PPO loss coefficients must be finite and nonnegative")
  samples = batch.log_probs.shape
  if (
    len(samples) == 0
    or any(x.shape != samples for x in (batch.values, batch.advantages, batch.returns))
    or any(
      x.shape[:-1] != samples
      for x in (batch.observations, batch.privileged, batch.actions)
    )
  ):
    raise ValueError("Incompatible sample shapes in PPO rollout")

  size = batch.log_probs.numel()
  if size < minibatches or size % minibatches:
    raise ValueError("Per-rank rollout size must divide evenly into PPO minibatches")
  obs = batch.observations.detach().flatten(end_dim=-2)
  privileged = batch.privileged.detach().flatten(end_dim=-2)
  actions = batch.actions.detach().flatten(end_dim=-2)
  old_log_prob = batch.log_probs.detach().flatten()
  old_values = batch.values.detach().flatten()
  returns = batch.returns.detach().flatten()
  advantage = batch.advantages.detach().flatten().float()
  moments = torch.stack((advantage.sum(), advantage.square().sum()))
  group.sum_(moments)
  mean, mean_square = moments / (size * group.world_size)
  advantage = (advantage - mean) / (mean_square - mean.square()).clamp_min(1e-8).sqrt()

  totals = advantage.new_zeros(6)
  imitation_total = advantage.new_zeros(())
  parameters = tuple(model.parameters())
  group.begin_update()
  for _ in range(epochs):
    order = torch.randperm(size, device=advantage.device)
    for indices in order.chunk(minibatches):
      log_prob, entropy, values = model.evaluate(
        obs[indices], privileged[indices], actions[indices]
      )
      log_ratio = (log_prob - old_log_prob[indices]).clamp(-20.0, 20.0)
      ratio = log_ratio.exp()
      clipped = ratio.clamp(1.0 - clip_ratio, 1.0 + clip_ratio)
      policy_loss = -torch.minimum(
        ratio * advantage[indices], clipped * advantage[indices]
      ).mean()
      previous_values = old_values[indices]
      targets = returns[indices]
      clipped_values = previous_values + (values - previous_values).clamp(
        -clip_ratio, clip_ratio
      )
      value_loss = torch.maximum(
        (values - targets).square(), (clipped_values - targets).square()
      ).mean()
      entropy_mean = entropy.mean()
      loss = (
        policy_loss
        + value_coefficient * value_loss
        - entropy_coefficient * entropy_mean
      )
      if imitation_loss is not None and imitation_weight:
        imitation = imitation_loss()
        loss = loss + imitation_weight * imitation
        imitation_total += imitation.detach()
      group.require_finite(loss, "Nonfinite PPO loss")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      group.average_gradients(parameters)
      grad_norm = nn.utils.clip_grad_norm_(parameters, max_grad_norm)
      group.require_finite(grad_norm, "Nonfinite PPO gradient norm")
      optimizer.step()
      with torch.no_grad():
        totals += torch.stack(
          (
            policy_loss,
            value_loss,
            entropy_mean,
            ((ratio - 1.0) - log_ratio).mean(),
            ((ratio - 1.0).abs() > clip_ratio).float().mean(),
            grad_norm,
          )
        )
  group.validate_update()
  group.sum_(totals)
  metrics = (totals / (epochs * minibatches * group.world_size)).tolist()
  result = dict(
    zip(
      (
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "grad_norm",
      ),
      metrics,
      strict=True,
    )
  )
  if imitation_loss is not None and imitation_weight:
    group.sum_(imitation_total)
    result["imitation_loss"] = float(imitation_total) / (
      epochs * minibatches * group.world_size
    )
  return result
