"""Distill upright and crouched Q1 recovery with on-policy corrective targets."""

import hashlib
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import tyro
from torch import Tensor

from supermimic.checkpoint import atomic_save
from supermimic.distributed import Distributed
from supermimic.recovery_balance import nominal_upright_target
from supermimic.recovery_env import RecoveryEnv
from supermimic.recovery_ppo import ActorCritic
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_teacher import recovery_teacher_actions
from supermimic.recovery_train import FORMAT, checkpoint_on, init_device
from supermimic.robot import Q1Robot


@dataclass
class Config:
  robot_xml: Path
  starts: Path
  output_dir: Path
  init_checkpoint: Path | None = None
  device: str = "cpu"
  num_envs: int = 32
  rounds: int = 24
  episode_steps: int = 160
  stand_steps: int = 100
  hidden: int = 128
  epochs: int = 5
  batch_size: int = 512
  history_rounds: int = 4
  learning_rate: float = 0.001
  save_interval: int = 6
  cpu_threads: int = 4
  seed: int = 0


@torch.no_grad()
def collect(
  env: RecoveryEnv,
  starts: RecoveryStarts,
  model: ActorCritic,
  indices: Tensor,
  rising: Tensor,
  nominal: Tensor,
  teacher_probability: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
  """Label states along a mixture of teacher and actor trajectories."""
  worlds = torch.arange(env.num_envs, device=env.device)
  anchor = torch.where(rising[:, None], starts.states[indices, 7:29], nominal)
  obs, _ = env.reset(worlds, indices)
  observed, targets = [], []
  finished = torch.zeros_like(rising)
  succeeded = torch.zeros_like(finished)
  for _ in range(env.episode_steps):
    teacher = recovery_teacher_actions(env, anchor, rising, nominal_target=nominal)
    state = env.simulator.qpos
    upright = 1 - 2 * state[:, 4:6].square().sum(dim=-1)
    teachable = (
      ~finished & (state[:, 2] >= 0.26) & (upright > 0.72) & ~env.support_contacts[:, 2]
    )
    observed.append(obs[teachable])
    targets.append(teacher[teachable])
    predicted = model.deterministic(obs)
    use_teacher = torch.rand(env.num_envs, device=env.device) < teacher_probability
    action = torch.where(use_teacher[:, None], teacher, predicted)
    obs, _, _, success, timeout = env.step(action)
    succeeded |= success & ~finished
    finished |= success | timeout
    if bool(finished.all()):
      break
  return (
    torch.cat(observed),
    torch.cat(targets),
    succeeded & ~rising,
    succeeded & rising,
  )


def optimize(
  model: ActorCritic,
  optimizer: torch.optim.Adam,
  observations: Tensor,
  actions: Tensor,
  cfg: Config,
) -> float:
  total = observations.new_zeros(())
  count = 0
  for _ in range(cfg.epochs):
    order = torch.randperm(len(observations), device=observations.device)
    for indices in order.split(cfg.batch_size):
      loss = (
        (model.deterministic(observations[indices]) - actions[indices]).square().mean()
      )
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(
        model.actor.parameters(), 1.0, error_if_nonfinite=True
      )
      optimizer.step()
      total += loss.detach() * len(indices)
      count += len(indices)
  return float(total / count)


def train(cfg: Config) -> None:
  if (
    min(
      cfg.rounds,
      cfg.epochs,
      cfg.batch_size,
      cfg.history_rounds,
      cfg.save_interval,
      cfg.cpu_threads,
      cfg.stand_steps,
      cfg.hidden,
    )
    < 1
    or cfg.num_envs < 2
    or cfg.num_envs % 2
    or cfg.episode_steps < cfg.stand_steps
    or cfg.seed < 0
    or not math.isfinite(cfg.learning_rate)
    or cfg.learning_rate <= 0
  ):
    raise ValueError("Invalid upright/crouched distillation configuration")
  if Distributed.from_environment().enabled:
    raise ValueError("Recovery distillation is single-process")
  started = time.monotonic()
  torch.set_num_threads(cfg.cpu_threads)
  torch.manual_seed(cfg.seed)
  device = init_device(cfg.device, Distributed.detached())
  robot = Q1Robot(cfg.robot_xml).to(device)
  starts = RecoveryStarts.load(cfg.starts, robot, device)
  upright = starts.pool(("upright",))
  crouched = starts.pool(("crouched",))
  env = RecoveryEnv(
    robot, starts, cfg.num_envs, device, cfg.episode_steps, cfg.stand_steps
  )
  model = ActorCritic(
    env.actor_obs_dim, env.critic_obs_dim, env.action_dim, cfg.hidden
  ).to(device)
  if cfg.init_checkpoint:
    payload = checkpoint_on(cfg.init_checkpoint, robot, device)
    model.load_state_dict(payload["model"])
  optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
  with cfg.starts.open("rb") as stream:
    starts_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
  cfg.output_dir.mkdir(parents=True, exist_ok=False)
  (cfg.output_dir / "config.json").write_text(
    json.dumps(asdict(cfg), indent=2, default=str) + "\n"
  )

  half = cfg.num_envs // 2
  rising = torch.arange(cfg.num_envs, device=device) >= half
  nominal = nominal_upright_target(env)
  history: deque[tuple[Tensor, Tensor]] = deque(maxlen=cfg.history_rounds)
  reference: tuple[Tensor, Tensor] | None = None
  for round_number in range(1, cfg.rounds + 1):
    indices = torch.cat(
      (
        upright[torch.randint(len(upright), (half,), device=device)],
        crouched[torch.randint(len(crouched), (half,), device=device)],
      )
    )
    # Always retain some teacher trajectories. Most late states come from the policy.
    teacher_probability = max(0.1, 1 - (round_number - 1) / max(1, cfg.rounds * 0.6))
    obs, targets, upright_success, crouched_success = collect(
      env, starts, model, indices, rising, nominal, teacher_probability
    )
    if not len(obs):
      raise RuntimeError("No states within the teacher's validated posture range")
    if reference is None:
      reference = (obs, targets)
    else:
      history.append((obs, targets))
    batches = [reference, *history]
    loss = optimize(
      model,
      optimizer,
      torch.cat([b[0] for b in batches]),
      torch.cat([b[1] for b in batches]),
      cfg,
    )
    row = {
      "round": round_number,
      "teacher_probability": teacher_probability,
      "mixed_rollout_upright": int(upright_success.sum()),
      "mixed_rollout_crouched": int(crouched_success.sum()),
      "per_class": half,
      "collected_samples": len(obs),
      "action_loss": loss,
      "elapsed_seconds": time.monotonic() - started,
    }
    with (cfg.output_dir / "metrics.jsonl").open("a") as stream:
      stream.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    if round_number == cfg.rounds or round_number % cfg.save_interval == 0:
      checkpoint = cfg.output_dir / f"distill_{round_number}.pt"
      atomic_save(
        {
          "format": FORMAT,
          "asset_sha256": robot.asset_sha256,
          "starts_sha256": starts_sha256,
          "update": 0,
          "hidden": cfg.hidden,
          "episode_steps": cfg.episode_steps,
          "stand_steps": cfg.stand_steps,
          "distillation_rounds": round_number,
          "model": model.state_dict(),
          "optimizer": optimizer.state_dict(),
        },
        checkpoint,
      )
      print(json.dumps({"checkpoint": str(checkpoint)}), flush=True)


def main() -> None:
  train(tyro.cli(Config))


if __name__ == "__main__":
  main()
