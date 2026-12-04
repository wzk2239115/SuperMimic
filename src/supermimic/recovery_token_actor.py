"""Proprioceptive skill selection and joint control for Q1 floor recovery."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from supermimic.recovery_ppo import ActorCritic
from supermimic.robot import Q1Robot

PHASE_NAMES = ("prefix", "micro", "stand")


class TokenHeads(nn.Module):
  def __init__(self, obs_dim: int, hidden: int, action_dim: int):
    super().__init__()
    self.features = nn.Sequential(
      nn.Linear(obs_dim, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU()
    )
    self.router = nn.Linear(hidden, len(PHASE_NAMES))
    self.experts = nn.Linear(hidden, len(PHASE_NAMES) * action_dim)
    for layer in (self.router, self.experts):
      nn.init.orthogonal_(layer.weight, gain=0.01)
      nn.init.zeros_(layer.bias)

  def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
    hidden = self.features(obs)
    return self.router(hidden), self.experts(hidden).unflatten(
      -1, (len(PHASE_NAMES), -1)
    )


class FloorActorCritic(ActorCritic):
  heads_type = TokenHeads

  def __init__(
    self,
    obs_dim: int,
    privileged_dim: int,
    action_dim: int,
    hidden: int = 128,
    *,
    fixed_action_std: float | None = None,
  ):
    super().__init__(
      obs_dim, privileged_dim, action_dim, hidden, fixed_action_std=fixed_action_std
    )
    self.actor = self.heads_type(obs_dim, hidden, action_dim)

  @staticmethod
  def _select(means: Tensor, tokens: Tensor) -> Tensor:
    indices = tokens[..., None, None].expand(*tokens.shape, 1, means.size(-1))
    return means.gather(-2, indices).squeeze(-2)

  def token_ids(self, obs: Tensor) -> Tensor:
    return self.actor.router(self.actor.features(obs)).argmax(dim=-1)

  def deterministic(self, obs: Tensor) -> Tensor:
    logits, means = self.actor(obs)
    return self._select(means, logits.argmax(dim=-1))

  def _mixture_log_prob(
    self, logits: Tensor, means: Tensor, actions: Tensor, log_std: Tensor
  ) -> Tensor:
    z = (actions.unsqueeze(-2) - means) * (-log_std).exp()
    scores = logits.log_softmax(-1) + self._log_prob(z, log_std)
    return torch.logsumexp(scores, dim=-1)

  @torch.no_grad()
  def act(self, obs: Tensor, privileged: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    logits, means = self.actor(obs)
    # Independent Gumbel noise samples the categorical router on device.
    tokens = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
    selected = self._select(means, tokens)
    log_std = self._action_log_std()
    actions = selected + log_std.exp() * torch.randn_like(selected)
    return (
      actions,
      self._mixture_log_prob(logits, means, actions, log_std),
      self.value(privileged),
    )

  def evaluate(
    self, obs: Tensor, privileged: Tensor, actions: Tensor
  ) -> tuple[Tensor, Tensor, Tensor]:
    logits, means = self.actor(obs)
    log_std = self._action_log_std()
    # The rollout stores the executed continuous latent. PPO scores its marginal
    # over tokens, exactly the distribution from which act() sampled it.
    log_prob = self._mixture_log_prob(logits, means, actions, log_std)
    # Conditional Gaussian entropy regularizes motor exploration; categorical
    # uncertainty would also reward ambiguity between identical experts.
    entropy = (log_std + 0.5 * (1.0 + math.log(2 * math.pi))).sum()
    return log_prob, entropy.expand_as(log_prob), self.value(privileged)

  def fit_demonstration_loss(
    self, obs: Tensor, actions: Tensor, tokens: Tensor
  ) -> Tensor:
    logits, means = self.actor(obs)
    expert = self._select(means, tokens)
    # tanh(latent) is proportional to the physical per-tick joint target change.
    return F.cross_entropy(logits, tokens) + F.mse_loss(expert.tanh(), actions.tanh())


class MotorTokenHeads(TokenHeads):
  """Learn motor corrections even where the parent expert's tanh saturated."""

  def __init__(self, obs_dim, hidden, action_dim):
    super().__init__(obs_dim, hidden, action_dim)
    self.correction = nn.Linear(hidden, len(PHASE_NAMES) * action_dim)
    nn.init.zeros_(self.correction.weight)
    nn.init.zeros_(self.correction.bias)

  def forward(self, obs):
    features = self.features(obs)
    means = self.experts(features).tanh() + self.correction(features.tanh())
    return self.router(features), means.unflatten(-1, (len(PHASE_NAMES), -1))


class CleanFloorActorCritic(FloorActorCritic):
  heads_type = MotorTokenHeads

  @staticmethod
  def simulation_action(motor_sample):
    # Keep the pre-clipping Gaussian sample for PPO likelihoods.
    bound = 1.0 - torch.finfo(motor_sample.dtype).eps / 2
    interior = motor_sample.clamp(-bound, bound).atanh()
    # tanh(±20) gives the original saturated motor command exactly in fp32.
    return torch.where(motor_sample.abs() >= 1, 20 * motor_sample.sign(), interior)

  def deterministic(self, obs):
    return self.simulation_action(super().deterministic(obs))

  def initialize_from_floor(self, state):
    incompatible = self.load_state_dict(state, strict=False)
    if (
      set(incompatible.missing_keys)
      != {"actor.correction.weight", "actor.correction.bias"}
      or incompatible.unexpected_keys
    ):
      raise ValueError("Incompatible parent for clean floor fine-tuning")
    # Exploration now measures a fraction of the motor increment, not an old latent.
    with torch.no_grad():
      self.log_std.fill_(math.log(0.06))


@dataclass(frozen=True)
class Demonstration:
  observations: Tensor
  actions: Tensor
  phase_rows: tuple[Tensor, ...]
  sha256: str

  def sample(self, size: int) -> tuple[Tensor, Tensor, Tensor]:
    # A long stand segment must not crowd the short lift out of BC minibatches.
    device = self.actions.device
    per_phase, extra = divmod(size, len(self.phase_rows))
    indices_by_phase, labels = [], []
    for phase, rows in enumerate(self.phase_rows):
      count = per_phase + int(phase < extra)
      draw = torch.randint(len(rows), (count,), device=device)
      indices_by_phase.append(rows[draw])
      labels.append(torch.full_like(draw, phase))
    indices = torch.cat(indices_by_phase)
    tokens = torch.cat(labels)
    return self.observations[indices], self.actions[indices], tokens


def load_demonstration(path: Path, robot: Q1Robot, device: str) -> Demonstration:
  with path.open("rb") as stream:
    sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as demo:
      if (
        demo["asset_sha256"].item() != robot.asset_sha256
        or tuple(demo["robot_joint_names"].tolist()) != robot.joint_names
        or demo["robot_name"].item() != "q1_v3"
        or demo["root_quat_order"].item() != "wxyz"
        or demo["sample_alignment"].item() != "pre_action"
        or demo["consecutive_standing_steps"].item() < 100
        or demo["fps"].item() != 50
        or demo["stand_passed"].item() is not True
      ):
        raise ValueError("Expected a successful aligned 50 Hz Q1 demonstration")
      obs = np.asarray(demo["actor_obs"], dtype=np.float32)
      actions = np.asarray(demo["actions"], dtype=np.float32)
      phases = demo["phase_ids"]
  if (
    obs.shape != (len(phases), robot.obs_dim)
    or actions.shape != (len(phases), robot.model.nu)
    or not np.isfinite(obs).all()
    or not np.isfinite(actions).all()
    or phases.ndim != 1
    or phases.dtype.kind not in "iu"
    or not np.array_equal(np.unique(phases), np.arange(len(PHASE_NAMES)))
    or np.any(phases[1:] < phases[:-1])
  ):
    raise ValueError(
      "Expected finite, aligned roll/lift/stand observation-action samples"
    )
  return Demonstration(
    torch.from_numpy(obs).to(device),
    torch.from_numpy(actions).to(device),
    tuple(
      torch.from_numpy(np.flatnonzero(phases == i)).to(device)
      for i in range(len(PHASE_NAMES))
    ),
    sha256,
  )


def library_references(manifest: Path) -> list[tuple[Path, str]]:
  records = json.loads(manifest.read_text())["references"]
  entries = [(manifest.parent / r["path"], r["sha256"]) for r in records]
  if not entries or len({sha for _, sha in entries}) != len(entries):
    raise ValueError("Expected distinct references in the frozen Q1 library")
  return entries


def load_library(
  manifest: Path, robot: Q1Robot, device: str
) -> tuple[Demonstration, Tensor, Tensor]:
  """Pool aligned phase labels across clips; never construct fictitious transitions between clips."""
  clips, anchors, progress = [], [], []
  rows = [[], [], []]
  offset = 0
  for path, expected in library_references(manifest):
    clip = load_demonstration(path, robot, device)
    if clip.sha256 != expected:
      raise ValueError(f"Changed recovery demonstration: {path}")
    with np.load(path, allow_pickle=False) as data:
      poses = data["qpos"]
      if (
        poses.shape != (len(clip.actions), robot.model.nq)
        or not np.isfinite(poses).all()
      ):
        raise ValueError(f"Invalid Q1 reference postures: {path}")
      for phase, ids in enumerate(clip.phase_rows):
        rows[phase].append(ids + offset)
        ticks = ids.cpu().numpy()
        samples = np.linspace(
          0, len(ticks) - 1, min(len(ticks), (16, 8, 6)[phase]), dtype=int
        )
        anchors.extend(poses[ticks[samples]])
        progress.extend(
          np.interp(
            samples,
            [0, max(1, len(ticks) - 1)],
            [(0.20, 0.72, 0.86)[phase], (0.72, 0.86, 1.0)[phase]],
          )
        )
    clips.append(clip)
    offset += len(clip.actions)
  identity = hashlib.sha256(" ".join(c.sha256 for c in clips).encode()).hexdigest()
  corpus = Demonstration(
    torch.cat([c.observations for c in clips]),
    torch.cat([c.actions for c in clips]),
    tuple(torch.cat(r) for r in rows),
    identity,
  )
  return (
    corpus,
    torch.as_tensor(np.asarray(anchors), device=device, dtype=torch.float32),
    torch.tensor(progress, device=device, dtype=torch.float32),
  )
