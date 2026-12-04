"""Train and evaluate a simulated Q1 controller on the independent get-up task."""

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro
from torch import Tensor

from supermimic.checkpoint import StopRequest, atomic_save
from supermimic.distributed import Distributed
from supermimic.recovery_balance import BalanceHandoff, balance_demonstrations
from supermimic.recovery_basin import BasinRecoveryEnv
from supermimic.recovery_clean import HOLD, CleanPolicyEnv
from supermimic.recovery_crouch import CrouchRecoveryEnv
from supermimic.recovery_deep_teacher import STAND_STEPS
from supermimic.recovery_env import RecoveryEnv
from supermimic.recovery_floor import (
  FLOOR_CLASSES,
  RESET_MIXES,
  FloorRecoveryEnv,
  FloorStartSampler,
  GuidedFloorEnv,
  SettlingFloorEnv,
  floor_difficulty,
  settling_sampler,
)
from supermimic.recovery_micro_lift import MicroLiftRecoveryEnv
from supermimic.recovery_ppo import ActorCritic, RolloutBatch, compute_gae, update_ppo
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_token_actor import (
  CleanFloorActorCritic,
  FloorActorCritic,
  load_demonstration,
  load_library,
)
from supermimic.robot import Q1Robot

FORMAT = "q1-recovery-ppo-v1"
TOKEN_GOALS = ("floor_recovery", "support_handoff")
FALLEN = ("face_up", "face_down", "left_side", "right_side", "folded")


@dataclass
class TrainCfg:
  robot_xml: Path
  starts: Path
  output_dir: Path
  device: str = "cpu"
  goal: Literal[
    "stand",
    "crouch",
    "micro_lift",
    "floor_recovery",
    "support_handoff",
    "clean_recovery",
  ] = "stand"
  demonstration: Path | None = None
  """Successful floor-to-standing teacher episode with action and token labels."""
  demonstration_library: Path | None = None
  """Frozen verified Q1 references for multi-clip imitation and posture guidance."""
  settling_parent: Path | None = None
  """Warm-start a new floor finetune, retaining the parent as a teacher below lift height."""
  clean_parent: Path | None = None
  """Floor policy whose weights initialize end-to-end clean recovery."""
  imitation_updates: int = 300
  """Supervised warm-up updates before floor-recovery PPO when a demo is supplied."""
  imitation_batch_size: int = 256
  imitation_weight: float = 0.15
  """Auxiliary demonstration loss weight during floor-recovery PPO."""
  reverse_updates: int = 500
  """Updates to shift reset sampling from standing transitions toward random falls."""
  crouch_balance_weight: float = 0.0
  """Weight of capture-point guidance in the crouch training reward."""
  micro_lift_min_height_m: float = 0.28
  micro_lift_max_height_m: float = 0.32
  micro_lift_balance_weight: float = 0.35
  start_class: str | None = None
  """Restrict training resets to one pose class."""
  num_envs: int = 1024
  """Total simulated environments across ranks."""
  updates: int = 600
  """Total target update count, including any updates from --resume."""
  rollout_steps: int = 32
  episode_steps: int = 500
  stand_steps: int = 100
  """Number of consecutive 50 Hz steps satisfying the selected goal."""
  upright_updates: int = 60
  crouch_updates: int = 60
  hidden: int = 128
  learning_rate: float = 3e-4
  fixed_action_std: float | None = None
  """Fix training exploration std in Gaussian latent coordinates."""
  epochs: int = 3
  minibatches: int = 4
  save_interval: int = 20
  save_seconds: int = 0
  """Also save when cumulative training time crosses this interval."""
  max_wall_seconds: int = 0
  seed: int = 0
  cpu_threads: int = 4
  randomize: bool = False
  balance_imitation: bool = False
  """Initialize the actor from an upright-only simulation balance teacher."""
  init_actor: Path | None = None
  """Load a prior recovery actor while initializing a new critic and optimizer."""
  resume: Path | None = None
  """Resume learner weights and optimizer into a fresh run directory."""


@dataclass
class EvalCfg:
  robot_xml: Path
  starts: Path
  checkpoint: Path
  output: Path
  device: str = "cpu"
  num_envs: int = 24
  cpu_threads: int = 4
  balance_handoff: bool = False
  """Let the balance controller take over only after the policy reaches upright."""
  record_success_dir: Path | None = None
  """Write successful 50 Hz simulator trajectories in a new directory."""


def checkpoint_on(path: Path, robot: Q1Robot, device: str) -> dict:
  payload = torch.load(path, map_location=device, weights_only=True)
  if payload["format"] != FORMAT or payload["asset_sha256"] != robot.asset_sha256:
    raise ValueError(
      "Recovery checkpoint does not match the Q1 model or training format"
    )
  return payload


def pose_counts(success: Tensor, completed: Tensor, labels: tuple[str, ...]) -> dict:
  return {
    label: {
      "successful": won,
      "episodes": total,
      "success_rate": won / total if total else None,
    }
    for label, won, total in zip(
      labels, success.tolist(), completed.tolist(), strict=True
    )
  }


def policy_type(goal):
  if goal == "clean_recovery":
    return CleanFloorActorCritic
  return FloorActorCritic if goal in TOKEN_GOALS else ActorCritic


def policy_from_checkpoint(payload: dict, env: RecoveryEnv, device: str) -> ActorCritic:
  architecture = policy_type(payload.get("goal"))
  model = architecture(
    env.actor_obs_dim,
    env.critic_obs_dim,
    env.action_dim,
    payload["hidden"],
    fixed_action_std=payload.get("fixed_action_std"),
  ).to(device)
  model.load_state_dict(payload["model"])
  model.eval()
  return model


def support_start_sampler(starts: RecoveryStarts) -> FloorStartSampler:
  """Draw physical reset classes independent of the number of stored frames."""
  falls = [label for label in FLOOR_CLASSES if label in starts.labels]
  if not falls:
    raise ValueError("Support-handoff training needs floor starts")
  approach_names = {"approach", *(f"approach_{pose}" for pose in FLOOR_CLASSES)}
  approach = [label for label in starts.labels if label in approach_names]
  prefixes = ["demo_prefix"] if "demo_prefix" in starts.labels else []
  groups = [(falls, 0.40), (approach, 0.40), (prefixes, 0.20)]
  weights = starts.states.new_zeros(len(starts.states))
  for labels, share in groups:
    for label in labels:
      rows = starts.pool((label,))
      weights[rows] = share / (len(labels) * rows.numel())
  cumulative = weights.cumsum(0)
  return FloorStartSampler(cumulative / cumulative[-1])


def build_pools(
  cfg: TrainCfg, starts: RecoveryStarts
) -> dict[str, Tensor | FloorStartSampler]:
  if cfg.goal == "clean_recovery":
    if not set(FLOOR_CLASSES).issubset(starts.labels):
      raise ValueError("Clean training needs all six classes of fallen starts")
    # Also revisit the archived supported states to learn the long hold.
    return {"clean_falls": FloorStartSampler.build(starts, "random_falls")}
  if cfg.settling_parent:
    return {
      "settle_entries": settling_sampler(starts, True),
      "settle_from_floor": settling_sampler(starts, False),
    }
  if cfg.goal == "support_handoff":
    return {"support_handoff": support_start_sampler(starts)}
  if cfg.goal == "floor_recovery":
    difficulty = floor_difficulty(starts) if cfg.demonstration_library else None
    return {
      stage: FloorStartSampler.build(starts, stage, difficulty) for stage in RESET_MIXES
    }
  if cfg.start_class is not None:
    return {cfg.start_class: starts.pool((cfg.start_class,))}
  if cfg.goal == "micro_lift":
    return {"micro_crouch": starts.pool(("micro_crouch",))}
  if cfg.goal == "crouch":
    return {"all": starts.pool(FALLEN)}
  pools = {"all": starts.pool(FALLEN)}
  if "upright" in starts.labels:
    pools["all"] = torch.cat((pools["all"], starts.pool(("upright",))))
  if "crouched" in starts.labels:
    pools["all"] = torch.cat((pools["all"], starts.pool(("crouched",))))
  if cfg.upright_updates:
    pools["upright"] = starts.pool(("upright",))
  if cfg.crouch_updates:
    pools["crouched"] = starts.pool(("upright", "crouched"))
  return pools


def stage_for(update: int, cfg: TrainCfg) -> str:
  if cfg.goal == "clean_recovery":
    return "clean_falls"
  if cfg.settling_parent:
    return "settle_entries" if update <= cfg.reverse_updates else "settle_from_floor"
  if cfg.goal == "support_handoff":
    return "support_handoff"
  if cfg.goal == "floor_recovery":
    if update > cfg.reverse_updates:
      return "random_falls"
    index = (update - 1) * 3 // cfg.reverse_updates
    return ("stand_from_support", "rise_from_support", "link_floor_to_rise")[index]
  if cfg.start_class is not None:
    return cfg.start_class
  if cfg.goal == "micro_lift":
    return "micro_crouch"
  if cfg.goal == "crouch":
    return "all"
  if update <= cfg.upright_updates:
    return "upright"
  if update <= cfg.upright_updates + cfg.crouch_updates:
    return "crouched"
  return "all"


def sample_starts(pool: Tensor | FloorStartSampler, count: int) -> Tensor:
  if isinstance(pool, FloorStartSampler):
    return pool.sample(count)
  return pool[torch.randint(pool.numel(), (count,), device=pool.device)]


@torch.no_grad()
def rollout(
  env: RecoveryEnv,
  model: ActorCritic,
  starts: RecoveryStarts,
  pool: Tensor | FloorStartSampler,
  start_indices: Tensor,
  steps: int,
) -> tuple[RolloutBatch, Tensor, Tensor, Tensor]:
  observations, critics, actions, log_probs, values = [], [], [], [], []
  rewards, next_values, dones, terminals = [], [], [], []
  completed = torch.zeros(len(starts.labels), dtype=torch.long, device=env.device)
  won = torch.zeros_like(completed)
  obs, critic = env.observations()
  micro_lift = isinstance(env, MicroLiftRecoveryEnv) and not env.standing_goal
  for _ in range(steps):
    action, log_prob, value = model.act(obs, critic)
    applied = (
      model.simulation_action(action)
      if isinstance(model, CleanFloorActorCritic)
      else action
    )
    next_obs, next_critic, reward, success, timeout = env.step(applied)
    terminated = success
    if isinstance(env, CleanPolicyEnv):
      terminated = success | (env.monitor.failure != 0)
    if micro_lift:
      lost_support = (
        ~env.support_contacts[:, :2].all(dim=-1) | env.support_contacts[:, 2]
      )
      terminated = success | lost_support
      reward = reward - 0.25 * lost_support
    done = terminated | timeout
    observations.append(obs)
    critics.append(critic)
    actions.append(action)
    log_probs.append(log_prob)
    values.append(value)
    rewards.append(reward)
    next_values.append(model.value(next_critic))
    dones.append(done)
    terminals.append(terminated)

    ended = done.nonzero(as_tuple=True)[0]
    if ended.numel():
      classes = starts.class_ids[start_indices[ended]]
      completed.index_add_(0, classes, torch.ones_like(classes))
      won.index_add_(0, classes, success[ended].long())
      replacement = sample_starts(pool, ended.numel())
      start_indices[ended] = replacement
      obs, critic = env.reset(ended, replacement)
    else:
      obs, critic = next_obs, next_critic

  reward_batch, value_batch = torch.stack(rewards), torch.stack(values)
  advantage, returns = compute_gae(
    reward_batch,
    value_batch,
    torch.stack(next_values),
    torch.stack(dones),
    torch.stack(terminals),
  )
  batch = RolloutBatch(
    observations=torch.stack(observations),
    privileged=torch.stack(critics),
    actions=torch.stack(actions),
    log_probs=torch.stack(log_probs),
    values=value_batch,
    advantages=advantage,
    returns=returns,
  )
  return batch, won, completed, reward_batch.mean()


def init_device(requested: str, group: Distributed) -> str:
  dev = torch.device(requested)
  if dev.type == "cpu":
    return "cpu"
  if dev.type != "cuda":
    raise ValueError("Recovery simulation supports CPU MuJoCo or CUDA MuJoCo Warp")
  index = group.local_rank if group.enabled else (dev.index or 0)
  if not 0 <= index < torch.cuda.device_count():
    raise ValueError(f"CUDA device {index} is unavailable")
  torch.cuda.set_device(index)
  return f"cuda:{index}"


def train(cfg: TrainCfg) -> None:
  positive = (
    cfg.updates,
    cfg.num_envs,
    cfg.rollout_steps,
    cfg.episode_steps,
    cfg.stand_steps,
    cfg.epochs,
    cfg.minibatches,
    cfg.save_interval,
    cfg.hidden,
    cfg.cpu_threads,
  )
  nonnegative = (
    cfg.upright_updates,
    cfg.crouch_updates,
    cfg.max_wall_seconds,
    cfg.save_seconds,
    cfg.seed,
  )
  if min(positive) < 1 or min(nonnegative) < 0 or cfg.stand_steps > cfg.episode_steps:
    raise ValueError("Invalid recovery updates, environment counts, or episode lengths")
  if (cfg.goal == "clean_recovery") != (cfg.clean_parent is not None):
    raise ValueError("Clean recovery requires --clean-parent")
  if cfg.clean_parent and (
    cfg.init_actor
    or cfg.settling_parent
    or cfg.demonstration_library
    or cfg.demonstration
    or cfg.balance_imitation
    or cfg.randomize
    or cfg.start_class
    or cfg.stand_steps != HOLD
  ):
    raise ValueError(
      "Clean recovery uses its floor parent, six physical conditions and the full clean hold"
    )
  if not 0.0 <= cfg.crouch_balance_weight <= 1.0 or (
    cfg.crouch_balance_weight and cfg.goal != "crouch"
  ):
    raise ValueError("Nonzero crouch balance weight in [0,1] requires --goal crouch")
  if cfg.settling_parent and (
    not cfg.demonstration_library or cfg.init_actor or cfg.imitation_updates
  ):
    raise ValueError(
      "Settling requires the verified reference library and zero imitation warmup"
    )
  if cfg.demonstration_library and (cfg.goal != "floor_recovery" or cfg.demonstration):
    raise ValueError(
      "A reference library requires floor_recovery and replaces a single demonstration"
    )
  if cfg.demonstration is not None and cfg.goal not in TOKEN_GOALS:
    raise ValueError("A token demonstration requires a floor or support-handoff goal")
  if cfg.goal == "support_handoff" and cfg.stand_steps != 10:
    raise ValueError("Use --stand-steps 10 for the live support handoff")
  if cfg.goal in TOKEN_GOALS:
    if (cfg.goal == "floor_recovery" and cfg.init_actor) or cfg.start_class:
      raise ValueError(
        "Floor recovery uses its own token actor and multi-pose start sampler"
      )
    if (
      min(cfg.reverse_updates, cfg.imitation_updates) < 0
      or cfg.imitation_batch_size < 1
    ):
      raise ValueError("Invalid floor curriculum or imitation counts")
    if not math.isfinite(cfg.imitation_weight) or cfg.imitation_weight < 0.0:
      raise ValueError("Imitation weight must be finite and nonnegative")
  if cfg.goal != "stand" and cfg.balance_imitation:
    raise ValueError("Use upright imitation only when training the standing goal")
  if cfg.resume and cfg.init_actor:
    raise ValueError("An actor initialization starts a new run and cannot also resume")
  if not math.isfinite(cfg.learning_rate) or cfg.learning_rate <= 0:
    raise ValueError("Learning rate must be finite and positive")
  if cfg.fixed_action_std is not None and (
    not math.isfinite(cfg.fixed_action_std) or cfg.fixed_action_std <= 0
  ):
    raise ValueError("Fixed action std must be finite and positive")
  begin = time.monotonic()
  torch.set_num_threads(cfg.cpu_threads)
  group = Distributed.from_environment(validation_mode="per_update")
  device = init_device(cfg.device, group)
  num_envs = group.share(cfg.num_envs, "Recovery environment count")
  if num_envs < 1 or num_envs * cfg.rollout_steps % cfg.minibatches:
    raise ValueError("Local rollout size must be positive and divisible by minibatches")
  group.initialize(device)
  try:
    with StopRequest() as stop:
      train_group(cfg, group, device, num_envs, begin, stop)
  finally:
    group.shutdown()


def train_group(
  cfg: TrainCfg,
  group: Distributed,
  device: str,
  num_envs: int,
  begin: float,
  stop: StopRequest,
) -> None:
  with group.checked("initialize recovery task"):
    torch.manual_seed(cfg.seed + group.rank)
    if (cfg.demonstration_library or cfg.clean_parent) and device.startswith("cuda"):
      torch.set_float32_matmul_precision("high")
    robot = Q1Robot(cfg.robot_xml).to(device)
    starts = RecoveryStarts.load(cfg.starts, robot, device)
    pools = build_pools(cfg, starts)
    if cfg.balance_imitation and not cfg.resume:
      balance_starts = starts.pool(("upright",))
    env_args = (robot, starts, num_envs, device, cfg.episode_steps, cfg.stand_steps)
    if cfg.clean_parent:
      # Four GPUs per physics step. The fourth pair replicates nominal friction.
      env = CleanPolicyEnv(
        *env_args,
        physics_timestep=(0.002, 0.001)[group.rank % 2],
        friction=(0.6, 0.4, 0.8)[(group.rank // 2) % 3],
      )
    elif cfg.goal == "support_handoff":
      env = BasinRecoveryEnv(*env_args, randomize=cfg.randomize)
    elif cfg.goal == "floor_recovery":
      floor_type = GuidedFloorEnv if cfg.demonstration_library else FloorRecoveryEnv
      if cfg.settling_parent:
        env = SettlingFloorEnv(
          *env_args, randomize=cfg.randomize and group.rank % 4 != 0
        )
      else:
        env = floor_type(*env_args, randomize=cfg.randomize)
    elif cfg.goal == "crouch":
      env = CrouchRecoveryEnv(
        *env_args, randomize=cfg.randomize, balance_weight=cfg.crouch_balance_weight
      )
    elif cfg.goal == "micro_lift":
      env = MicroLiftRecoveryEnv(
        *env_args,
        randomize=cfg.randomize,
        min_height_m=cfg.micro_lift_min_height_m,
        max_height_m=cfg.micro_lift_max_height_m,
        balance_weight=cfg.micro_lift_balance_weight,
      )
    else:
      env = RecoveryEnv(*env_args, randomize=cfg.randomize)
    architecture = policy_type(cfg.goal)
    demonstration = (
      load_demonstration(cfg.demonstration, robot, device)
      if cfg.demonstration
      else None
    )
    if cfg.demonstration_library:
      demonstration, poses, progress = load_library(
        cfg.demonstration_library, robot, device
      )
      env.set_reference(poses, progress)
    model = architecture(
      env.actor_obs_dim,
      env.critic_obs_dim,
      22,
      cfg.hidden,
      fixed_action_std=cfg.fixed_action_std,
    ).to(device)
    source_metadata = {}
    prefix_teacher = None
    if cfg.settling_parent:
      initial = checkpoint_on(cfg.settling_parent, robot, device)
      if (
        initial.get("goal") != "floor_recovery"
        or initial["demonstration_sha256"] != demonstration.sha256
        or initial["hidden"] != cfg.hidden
      ):
        raise ValueError(
          "Expected a compatible floor checkpoint from this verified library"
        )
      prefix_teacher = policy_from_checkpoint(initial, env, device).requires_grad_(
        False
      )
      if not cfg.resume:
        model.load_state_dict(initial["model"])
      with cfg.settling_parent.open("rb") as f:
        source_metadata["settling_parent_sha256"] = hashlib.file_digest(
          f, "sha256"
        ).hexdigest()
      source_metadata["settling_parent_update"] = initial["update"]
    if cfg.goal == "support_handoff" and demonstration:
      source_metadata["demonstration_sha256"] = demonstration.sha256
    if cfg.init_actor:
      initial = checkpoint_on(cfg.init_actor, robot, device)
      if initial["hidden"] != cfg.hidden:
        raise ValueError("Initialized actor must match the requested model width")
      if cfg.goal == "support_handoff":
        if initial.get("goal") != "floor_recovery":
          raise ValueError(
            "Initialize support_handoff from a floor_recovery token actor"
          )
        if demonstration and demonstration.sha256 != initial.get(
          "demonstration_sha256"
        ):
          raise ValueError("Prefix imitation requires the original floor demonstration")
        with cfg.init_actor.open("rb") as stream:
          parent_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        source_metadata = {
          "source_checkpoint_sha256": parent_digest,
          "source_train_sha256": initial["starts_sha256"],
          "source_episode_steps": initial["episode_steps"],
          "source_update": initial["update"],
          "demonstration_sha256": initial.get("demonstration_sha256"),
        }
        with torch.no_grad():
          if initial.get("fixed_action_std") is not None:
            model.log_std.fill_(math.log(initial["fixed_action_std"]))
          else:
            model.log_std.copy_(initial["model"]["log_std"])
      actor = {
        key.removeprefix("actor."): value
        for key, value in initial["model"].items()
        if key.startswith("actor.")
      }
      model.actor.load_state_dict(actor)
    if cfg.clean_parent:
      # Parent logits and latent means can be very large. Keep their first updates
      # small while the new motor correction and value function learn the task.
      inherited = [
        p
        for name, p in model.actor.named_parameters()
        if not name.startswith("correction.")
      ]
      optimizer = torch.optim.Adam(
        [
          {"params": inherited, "lr": cfg.learning_rate * 0.04, "lr_scale": 0.04},
          {
            "params": [*model.actor.correction.parameters(), model.log_std],
            "lr_scale": 1.0,
          },
          {"params": model.critic.parameters(), "lr_scale": 1.0},
        ],
        lr=cfg.learning_rate,
      )
    else:
      optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    with cfg.starts.open("rb") as stream:
      starts_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if cfg.clean_parent:
      parent = checkpoint_on(cfg.clean_parent, robot, device)
      if (
        parent.get("goal") != "floor_recovery"
        or parent["hidden"] != cfg.hidden
        or parent["starts_sha256"] != starts_digest
        or cfg.episode_steps != parent["episode_steps"] + HOLD - STAND_STEPS
      ):
        raise ValueError(
          "Clean PPO requires the original floor actor, train bank and recovery deadline"
        )
      with cfg.clean_parent.open("rb") as stream:
        source_metadata["clean_parent_sha256"] = hashlib.file_digest(
          stream, "sha256"
        ).hexdigest()
      source_metadata["source_update"] = parent["update"]
      if not cfg.resume:
        model.initialize_from_floor(parent["model"])
    first_update = 1
    previous_seconds = 0.0
    previous_steps = 0
    if cfg.resume:
      payload = checkpoint_on(cfg.resume, robot, device)
      if source_metadata.get("clean_parent_sha256") != payload.get(
        "clean_parent_sha256"
      ):
        raise ValueError("Resume requires the same clean parent")
      if payload.get("settling_parent_sha256") != source_metadata.get(
        "settling_parent_sha256"
      ):
        raise ValueError("Resume requires the same settling parent and objective")
      if cfg.goal != payload.get("goal", "stand"):
        raise ValueError("Resume requires the original recovery goal")
      if starts_digest != payload["starts_sha256"]:
        raise ValueError("Resume requires the original training start bank")
      if (cfg.hidden, cfg.episode_steps, cfg.stand_steps) != (
        payload["hidden"],
        payload["episode_steps"],
        payload["stand_steps"],
      ):
        raise ValueError("Resume requires matching model width and episode criteria")
      if cfg.goal == "micro_lift" and (
        cfg.micro_lift_min_height_m,
        cfg.micro_lift_max_height_m,
        cfg.micro_lift_balance_weight,
      ) != (
        payload["micro_lift_min_height_m"],
        payload["micro_lift_max_height_m"],
        payload["micro_lift_balance_weight"],
      ):
        raise ValueError("Resume requires the same micro-lift objective")
      if cfg.goal == "floor_recovery" and (
        payload["demonstration_sha256"]
        != (demonstration.sha256 if demonstration else None)
        or cfg.reverse_updates != payload["reverse_updates"]
      ):
        raise ValueError(
          "Resume requires the original demonstration and floor curriculum duration"
        )
      if cfg.goal == "support_handoff":
        for key in (
          "source_checkpoint_sha256",
          "source_train_sha256",
          "source_episode_steps",
          "source_update",
          "demonstration_sha256",
        ):
          if key in payload:
            source_metadata[key] = payload[key]
        if demonstration and demonstration.sha256 != source_metadata.get(
          "demonstration_sha256"
        ):
          raise ValueError("Prefix imitation requires the original demonstration")
      model.load_state_dict(payload["model"])
      optimizer.load_state_dict(payload["optimizer"])
      if not cfg.clean_parent:
        for param_group in optimizer.param_groups:
          param_group["lr"] = cfg.learning_rate
      previous_seconds = float(payload.get("training_seconds", 0.0))
      first_update = payload["update"] + 1
      previous_steps = payload.get("global_env_steps")
      torch.manual_seed(cfg.seed + group.rank + first_update * group.world_size)
      if first_update > cfg.updates:
        raise ValueError("Target updates must exceed the resumed checkpoint update")
    if group.main:
      cfg.output_dir.mkdir(parents=True, exist_ok=False)
      (cfg.output_dir / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2, default=str) + "\n"
      )
  group.broadcast_parameters([model])
  auxiliary_loss = None
  if demonstration is not None:
    assert isinstance(model, FloorActorCritic)

    def sample_imitation_loss() -> Tensor:
      if cfg.goal == "support_handoff":
        prefix = demonstration.phase_rows[0]
        indices = prefix[
          torch.randint(len(prefix), (cfg.imitation_batch_size,), device=device)
        ]
        return model.fit_demonstration_loss(
          demonstration.observations[indices],
          demonstration.actions[indices],
          torch.zeros_like(indices),
        )
      imitation = model.fit_demonstration_loss(
        *demonstration.sample(cfg.imitation_batch_size)
      )
      if prefix_teacher is not None:
        # The archived policy is a proprioceptive teacher for the already learned floor phase.
        flat = batch.observations.flatten(0, 1)
        idx = torch.randint(len(flat), (cfg.imitation_batch_size,), device=device)
        obs = flat[idx]
        below_lift = (
          batch.privileged.flatten(0, 1)[idx, env.actor_obs_dim]
          < 0.32 / env.nominal_height
        )
        with torch.no_grad():
          target_token = prefix_teacher.token_ids(obs)
          target = prefix_teacher.deterministic(obs).tanh()
        logits, means = model.actor(obs)
        command = model._select(means, target_token).tanh()
        error = (command - target).square().mean(
          -1
        ) + torch.nn.functional.cross_entropy(logits, target_token, reduction="none")
        imitation += (error * below_lift).sum() / below_lift.sum().clamp_min(1)
      return imitation

    auxiliary_loss = sample_imitation_loss
    if not cfg.resume and cfg.goal != "support_handoff":
      parameters = tuple(model.actor.parameters())
      for step in range(cfg.imitation_updates):
        group.begin_update()
        loss = sample_imitation_loss()
        group.require_finite(loss, "Nonfinite floor demonstration loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        group.average_gradients(parameters)
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        group.require_finite(grad_norm, "Nonfinite demonstration gradient")
        group.validate_update()
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == cfg.imitation_updates:
          value = group.mean([float(loss.detach())])[0]
          if group.main:
            print(json.dumps({"imitation_update": step + 1, "loss": value}), flush=True)
  if cfg.balance_imitation and not cfg.resume:
    with group.checked("collect upright balance demonstrations"):
      demo_obs, demo_actions = balance_demonstrations(
        env, starts, balance_starts, cfg.stand_steps + 32
      )
    actor_parameters = tuple(model.actor.parameters())
    for _ in range(10):
      group.begin_update()
      imitation_loss = (model.deterministic(demo_obs) - demo_actions).square().mean()
      group.require_finite(imitation_loss, "Nonfinite balance imitation loss")
      optimizer.zero_grad(set_to_none=True)
      imitation_loss.backward()
      group.average_gradients(actor_parameters)
      group.validate_update()
      optimizer.step()
    loss = group.mean([float(imitation_loss.detach())])[0]
    if group.main:
      print(json.dumps({"balance_imitation_loss": loss}), flush=True)
  ids = torch.arange(num_envs, device=device)
  stage = None
  selected = torch.empty_like(ids)
  last_save_seconds = previous_seconds
  for update in range(first_update, cfg.updates + 1):
    phase = stage_for(update, cfg)
    pool = pools[phase]
    with group.checked("collect recovery rollout"):
      if phase != stage:
        if stage is None or cfg.goal != "floor_recovery":
          selected = sample_starts(pool, num_envs)
          env.reset(ids, selected)
        stage = phase
      batch, success, completed, reward = rollout(
        env, model, starts, pool, selected, cfg.rollout_steps
      )
    stats = update_ppo(
      model,
      optimizer,
      batch,
      group,
      epochs=cfg.epochs,
      minibatches=cfg.minibatches,
      entropy_coefficient=0.0001 if cfg.clean_parent else 0.005,
      imitation_loss=auxiliary_loss,
      imitation_weight=cfg.imitation_weight,
    )
    if cfg.clean_parent:
      kl = stats["approx_kl"]
      multiplier = 0.5 if kl > 0.025 else (1.05 if kl < 0.005 else 1.0)
      for params in optimizer.param_groups:
        nominal = cfg.learning_rate * params["lr_scale"]
        params["lr"] = min(nominal, max(nominal * 0.05, params["lr"] * multiplier))
      stats["motor_learning_rate"] = optimizer.param_groups[1]["lr"]
    group.sum_(success)
    group.sum_(completed)
    group.sum_(reward)
    devices = None
    if cfg.clean_parent and update == first_update:
      actor_device = next(model.actor.parameters()).device
      devices = group.objects(
        dict(
          rank=group.rank,
          actor=str(actor_device),
          physics=str(env.simulator.qpos.device),
          name=torch.cuda.get_device_name(actor_device)
          if actor_device.type == "cuda"
          else actor_device.type,
        )
      )
    elapsed = time.monotonic() - begin
    stop_now = group.any(
      stop.requested
      or bool(group.main and cfg.max_wall_seconds and elapsed >= cfg.max_wall_seconds)
    )
    save_now = stop_now or update == cfg.updates or update % cfg.save_interval == 0
    training_time = previous_seconds + elapsed
    if cfg.save_seconds and (
      int(training_time // cfg.save_seconds)
      > int(last_save_seconds // cfg.save_seconds)
      or last_save_seconds < 300 <= training_time
    ):
      save_now = True
    with group.checked("save recovery metrics and checkpoint"):
      if group.main:
        global_steps = (
          previous_steps
          + (update - first_update + 1) * cfg.rollout_steps * cfg.num_envs
          if previous_steps is not None
          else None
        )
        metrics = {
          "update": update,
          "stage": stage,
          "goal": cfg.goal,
          "ranks": group.world_size,
          "num_envs": cfg.num_envs,
          "elapsed_seconds": elapsed,
          "training_seconds": previous_seconds + elapsed,
          "global_env_steps": global_steps,
          "reward_mean": float(reward) / group.world_size,
          "per_pose_class": pose_counts(success, completed, starts.labels),
          **stats,
        }
        if devices is not None:
          metrics["devices_after_ppo_update"] = devices
        with (cfg.output_dir / "metrics.jsonl").open("a") as stream:
          stream.write(json.dumps(metrics) + "\n")
        print(json.dumps(metrics), flush=True)
        if save_now:
          last_save_seconds = training_time
          checkpoint = cfg.output_dir / f"recovery_{update}.pt"
          atomic_save(
            {
              "format": FORMAT,
              "asset_sha256": robot.asset_sha256,
              "starts_sha256": starts_digest,
              **source_metadata,
              **(
                {
                  "demonstration_sha256": demonstration.sha256
                  if demonstration
                  else None,
                  "reverse_updates": cfg.reverse_updates,
                }
                if cfg.goal == "floor_recovery"
                else {}
              ),
              "update": update,
              "training_seconds": previous_seconds + elapsed,
              "global_env_steps": global_steps,
              "goal": cfg.goal,
              "crouch_balance_weight": cfg.crouch_balance_weight,
              "micro_lift_min_height_m": cfg.micro_lift_min_height_m,
              "micro_lift_max_height_m": cfg.micro_lift_max_height_m,
              "micro_lift_balance_weight": cfg.micro_lift_balance_weight,
              "hidden": cfg.hidden,
              "episode_steps": cfg.episode_steps,
              "stand_steps": cfg.stand_steps,
              "fixed_action_std": cfg.fixed_action_std,
              "model": model.state_dict(),
              "optimizer": optimizer.state_dict(),
            },
            checkpoint,
          )
          print(json.dumps({"checkpoint": str(checkpoint)}), flush=True)
    if stop_now:
      break


def _save_successful_rollouts(
  directory: Path,
  env: RecoveryEnv,
  starts: RecoveryStarts,
  offset: int,
  positions: list[Tensor],
  successful_steps: Tensor,
  goal: str,
) -> list[dict]:
  """Export reset-through-success clips and the first sustained goal frame."""
  results = []
  steps = successful_steps.tolist()
  data = torch.stack(positions).cpu().numpy()
  name = {
    "stand": "standing",
    "floor_recovery": "standing",
    "support_handoff": "support_handoff",
    "crouch": "crouch",
    "micro_lift": "micro_lift",
  }[goal]
  step_key = f"first_sustained_{name}_step"
  for world, success_step in enumerate(steps):
    if success_step < env.stand_steps:
      continue
    index = offset + world
    label = starts.labels[int(starts.class_ids[index])]
    first_goal_step = success_step - env.stand_steps + 1
    output = directory / f"rollout_{index:04d}.npz"
    with output.open("xb") as stream:
      np.savez_compressed(
        stream,
        qpos=data[: success_step + 1, world],
        robot_joint_names=np.asarray(env.robot.joint_names),
        robot_name="q1_v3",
        root_quat_order="wxyz",
        fps=50.0,
        pose_class=label,
        start_index=index,
        successful_step=success_step,
        **{step_key: first_goal_step},
      )
    results.append(
      {
        "path": str(output),
        "pose_class": label,
        step_key: first_goal_step,
        f"seconds_to_{name}": first_goal_step / 50,
        "successful_step": success_step,
        "dynamic_token_slots_at_25hz": (first_goal_step + 1) // 2,
      }
    )
  return results


@torch.no_grad()
def evaluate(cfg: EvalCfg) -> None:
  if min(cfg.num_envs, cfg.cpu_threads) < 1:
    raise ValueError("Evaluation environment and CPU thread counts must be positive")
  if cfg.output.exists():
    raise FileExistsError(cfg.output)
  torch.set_num_threads(cfg.cpu_threads)
  device = init_device(cfg.device, Distributed.detached())
  robot = Q1Robot(cfg.robot_xml).to(device)
  starts = RecoveryStarts.load(cfg.starts, robot, device)
  payload = checkpoint_on(cfg.checkpoint, robot, device)
  goal = payload.get("goal", "stand")
  if cfg.balance_handoff and goal != "stand":
    raise ValueError("The upright balance handoff requires a standing checkpoint")
  local_envs = min(len(starts.states), cfg.num_envs)
  env_args = (
    robot,
    starts,
    local_envs,
    device,
    payload["episode_steps"],
    payload["stand_steps"],
  )
  if goal == "micro_lift":
    env = MicroLiftRecoveryEnv(
      *env_args,
      min_height_m=payload["micro_lift_min_height_m"],
      max_height_m=payload["micro_lift_max_height_m"],
      balance_weight=payload["micro_lift_balance_weight"],
    )
  elif goal == "support_handoff":
    env = BasinRecoveryEnv(*env_args)
  elif goal == "floor_recovery":
    env = FloorRecoveryEnv(*env_args)
  elif goal == "clean_recovery":
    env = CleanPolicyEnv(*env_args)
  else:
    env_class = CrouchRecoveryEnv if goal == "crouch" else RecoveryEnv
    env = env_class(*env_args)
  model = policy_from_checkpoint(payload, env, device)
  ids = torch.arange(local_envs, device=device)
  passed = torch.zeros(len(starts.states), dtype=torch.bool, device=device)
  longest_hold = torch.zeros_like(passed, dtype=torch.long)
  peak_height = starts.states[:, 2].clone()
  handoff_reached = torch.zeros_like(passed)
  recorded: list[dict] = []
  if cfg.record_success_dir is not None:
    cfg.record_success_dir.mkdir(parents=True, exist_ok=False)
  for start in range(0, len(starts.states), local_envs):
    current = (ids + start).clamp_max(len(starts.states) - 1)
    valid = min(local_envs, len(starts.states) - start)
    obs, _ = env.reset(ids, current)
    finished = ids >= valid
    success = torch.zeros_like(finished)
    used_handoff = torch.zeros_like(finished)
    handoff = BalanceHandoff(env) if cfg.balance_handoff else None
    hold = torch.zeros_like(ids)
    height = starts.states[current, 2].clone()
    positions = (
      [env.simulator.qpos.clone()] if cfg.record_success_dir is not None else []
    )
    successful_steps = torch.zeros_like(ids)
    for step in range(1, payload["episode_steps"] + 1):
      action = model.deterministic(obs)
      if handoff is not None:
        action, active = handoff.action(action)
        used_handoff |= active & ~finished
      obs, _, _, stood_up, timeout = env.step(action)
      just_succeeded = stood_up & ~finished
      success |= just_succeeded
      if cfg.record_success_dir is not None:
        positions.append(env.simulator.qpos.clone())
        successful_steps = torch.where(just_succeeded, step, successful_steps)
      hold = torch.where(finished, hold, torch.maximum(hold, env.stand_count))
      height = torch.where(
        finished, height, torch.maximum(height, env.simulator.qpos[:, 2])
      )
      finished |= stood_up | timeout
      if isinstance(env, CleanPolicyEnv):
        finished |= env.monitor.failure != 0
      if goal == "micro_lift":
        finished |= (
          ~env.support_contacts[:, :2].all(dim=-1) | env.support_contacts[:, 2]
        )
      if bool(finished.all()):
        break
    passed[start : start + valid] = success[:valid]
    longest_hold[start : start + valid] = hold[:valid]
    peak_height[start : start + valid] = height[:valid]
    handoff_reached[start : start + valid] = used_handoff[:valid]
    if cfg.record_success_dir is not None:
      recorded.extend(
        _save_successful_rollouts(
          cfg.record_success_dir,
          env,
          starts,
          start,
          positions,
          successful_steps[:valid],
          goal,
        )
      )

  nclasses = len(starts.labels)
  success = torch.zeros(nclasses, dtype=torch.long, device=device)
  success.index_add_(0, starts.class_ids, passed.long())
  completed = torch.bincount(starts.class_ids, minlength=nclasses)
  classes = pose_counts(success, completed, starts.labels)
  for class_id, label in enumerate(starts.labels):
    mask = starts.class_ids == class_id
    classes[label][f"longest_{goal}_seconds"] = float(longest_hold[mask].max()) * 0.02
    classes[label]["mean_peak_pelvis_height_m"] = float(peak_height[mask].mean())
    if cfg.balance_handoff:
      classes[label]["handoff_episodes"] = int(handoff_reached[mask].sum())
  result = {
    "checkpoint": str(cfg.checkpoint),
    "start_bank": str(cfg.starts),
    "stand_steps": payload["stand_steps"],
    "episode_steps": payload["episode_steps"],
    "goal": goal,
    "per_pose_class": classes,
  }
  if starts.depth_bands_m is not None:
    depth_results = {}
    for depth in torch.unique(starts.depth_bands_m):
      mask = starts.depth_bands_m == depth
      depth_results[f"{float(depth):.3f}"] = {
        "episodes": int(mask.sum()),
        "successful": int(passed[mask].sum()),
        f"longest_{goal}_seconds": float(longest_hold[mask].max()) * 0.02,
        "mean_peak_pelvis_height_m": float(peak_height[mask].mean()),
      }
    result["per_depth_band_m"] = depth_results
  if cfg.balance_handoff:
    result["balance_handoff"] = True
  if cfg.record_success_dir is not None:
    result["successful_rollouts"] = recorded
  cfg.output.parent.mkdir(parents=True, exist_ok=True)
  with cfg.output.open("x") as stream:
    stream.write(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result), flush=True)


def main() -> None:
  train(tyro.cli(TrainCfg))


def eval_main() -> None:
  evaluate(tyro.cli(EvalCfg))


if __name__ == "__main__":
  main()
