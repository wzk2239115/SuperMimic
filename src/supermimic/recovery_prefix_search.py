"""Search smooth corrections to a successful Q1 floor prefix in batched simulation."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from torch import Tensor

from supermimic.recovery_basin import BasinRecoveryEnv
from supermimic.recovery_deep_distill import digest
from supermimic.recovery_env import TARGET_STEP_RAD
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_token_actor import load_demonstration
from supermimic.robot import Q1Robot


@dataclass
class Config:
  robot_xml: Path
  starts: Path
  demo: Path
  output_dir: Path
  device: str = "cuda"
  population: int = 64
  generations: int = 4
  settle_steps: int = 50
  candidate_count: int = 3  # Perturbed candidates in addition to the nominal control.
  knots: int = 5
  seed: int = 8017
  start_indices: tuple[int, ...] = ()
  native_seed_dir: Path | None = None


def prefix_targets(path: Path, robot: Q1Robot, device: str):
  demo = load_demonstration(path, robot, device)
  n = len(demo.phase_rows[0])
  # Samples are pre-action aligned. The first micro sample contains the target
  # left behind by the last prefix action, even if the joint hit a limit.
  with np.load(path, allow_pickle=False) as archive:
    targets = torch.tensor(
      archive["joint_target_rad"], device=device, dtype=torch.float32
    )
  if targets.shape != demo.actions.shape or not torch.isfinite(targets).all():
    raise ValueError("Expected one finite joint target per demonstration action")
  return targets[1 : n + 1], demo.actions[:n], demo.sha256


def roll(
  env: BasinRecoveryEnv,
  row: int,
  targets: Tensor,
  nominal: Tensor,
  knots: Tensor,
  settle: int,
):
  worlds = torch.arange(env.num_envs, device=env.device)
  env.reset(worlds, torch.full_like(worlds, row))
  zero = (
    env.robot.default_q
    + env.simulator.context[:, env.robot.context_layout.motor_offset]
  )
  lower, upper = env.robot.joint_limits.unbind(-1)
  # Start the residual smoothly at zero. Hold its final value through settling.
  curve = torch.cat((torch.zeros_like(knots[:, :1]), knots), dim=1)
  length = len(targets)
  actions = targets.new_empty((env.num_envs, length + settle, env.action_dim))
  longest = torch.zeros_like(worlds)
  best_window = targets.new_zeros(len(worlds))
  window = targets.new_zeros((10, len(worlds)))
  window_sum = torch.zeros_like(best_window)
  for tick in range(length + settle):
    frame = min(tick, length - 1)
    progress = (frame + 1) * knots.shape[1] / length
    k = min(int(progress), knots.shape[1] - 1)
    u = progress - k
    residual = curve[:, k].lerp(curve[:, k + 1], u * u * (3 - 2 * u))
    target = (targets[frame] + residual).clamp(lower, upper)
    previous = zero + env.simulator.action_scale * env.simulator.last_action
    delta = ((target - previous) / TARGET_STEP_RAD).clamp(-0.9999999, 0.9999999)
    latent = delta.atanh()
    if tick < length:
      # Preserve the exact source latent when this world's previous command
      # makes it a realization of the nominal setpoint (including joint limits).
      original = nominal[tick]
      realized = (previous + TARGET_STEP_RAD * original.tanh()).clamp(lower, upper)
      exact = (residual == 0) & ((realized - target).abs() <= 4e-7)
      latent = torch.where(exact, original, latent)
    actions[:, tick] = latent
    env.step(latent)
    longest = longest.maximum(env.stand_count)
    slot = tick % len(window)
    # When every candidate misses the full gate, prefer windows where both
    # feet actually bear weight *while* the torso and capture point recover.
    feet_only = env.support_contacts[:, :2].all(-1) & ~env.support_contacts[:, 2]
    loaded = (
      feet_only
      & (env.foot_load_bw.amin(-1) >= 0.08)
      & (env.foot_load_bw.sum(-1) >= 0.60)
    )
    margin = torch.sigmoid((env.geometry[:, 0] - 0.005) / 0.015)
    upright = ((env.geometry[:, 2] + 1) / 1.60).clamp(0, 1)
    quality = 0.45 * env.score + 0.55 * loaded * upright * (0.35 + 0.65 * margin)
    window_sum += quality - window[slot]
    window[slot].copy_(quality)
    if tick >= len(window) - 1:
      best_window = best_window.maximum(window_sum / len(window))
  # One additional exact consecutive ready tick outranks every difference in
  # the bounded secondary shaping score. A ten-tick handoff outranks all misses.
  scores = longest.clamp_max(10).float() + 0.5 * best_window.clamp(0, 1)
  return scores, longest, actions


@dataclass
class Candidate:
  score: float
  longest: int
  actions: np.ndarray
  knots: np.ndarray


@torch.inference_mode()
def search(cfg: Config) -> None:
  if (
    cfg.population < 4
    or cfg.generations < 1
    or cfg.candidate_count < 1
    or cfg.settle_steps < 0
    or cfg.knots < 1
    or cfg.seed < 0
  ):
    raise ValueError(
      "Need population >= 4, positive generations/candidates/knots and nonnegative settling and seed"
    )
  rank = int(os.environ.get("LOCAL_RANK", "0"))
  ranks = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
  if not 0 <= rank < ranks or int(os.environ.get("WORLD_SIZE", ranks)) != ranks:
    raise ValueError("Use one host with one worker per selected device")
  torch.set_num_threads(1)
  device = f"cuda:{rank}" if cfg.device == "cuda" else cfg.device
  if device.startswith("cuda"):
    torch.cuda.set_device(device)
  robot = Q1Robot(cfg.robot_xml).to(device)
  starts = RecoveryStarts.load(cfg.starts, robot, device)
  indices = cfg.start_indices or tuple(range(min(len(starts.states), ranks)))
  if (
    len(set(indices)) != len(indices)
    or len(indices) > ranks
    or min(indices) < 0
    or max(indices) >= len(starts.states)
  ):
    raise ValueError("Select at most one unique in-range start per worker")
  if rank >= len(indices):
    return
  row = indices[rank]
  seed = cfg.seed + row
  generator = torch.Generator(device=device).manual_seed(seed)
  torch.manual_seed(seed)
  seed_metadata = {}
  if cfg.native_seed_dir is None:
    targets, nominal, demo_sha = prefix_targets(cfg.demo, robot, device)
  else:
    seed_path = cfg.native_seed_dir / f"start-{row}.npz"
    demo_sha = digest(cfg.demo)
    with np.load(seed_path, allow_pickle=False) as ref:
      targets = torch.as_tensor(ref["targets"], dtype=torch.float32, device=device)
      nominal = torch.as_tensor(ref["actions"], dtype=torch.float32, device=device)
      if (
        cfg.settle_steps != 0
        or ref["fps"].item() != 50
        or ref["start_index"].item() != row
        or ref["asset_sha256"].item() != robot.asset_sha256
        or ref["starts_sha256"].item() != digest(cfg.starts)
        or ref["demo_sha256"].item() != demo_sha
        or targets.ndim != 2
        or targets.shape != nominal.shape
        or targets.shape[1] != robot.model.nu
        or not 1 <= ref["executed_steps"].item() <= len(targets)
        or not torch.isfinite(targets).all()
        or not torch.isfinite(nominal).all()
      ):
        raise ValueError(f"Incompatible native floor replay {seed_path}")
      seed_metadata = dict(
        native_seed_sha256=digest(seed_path),
        floor_reference_sha256=ref["floor_reference_sha256"].item(),
      )
  n = len(targets) + cfg.settle_steps
  env = BasinRecoveryEnv(
    robot, starts, cfg.population, device, episode_steps=n, stand_steps=10
  )
  # These limits describe absolute setpoint corrections in radians. The intact
  # actuator limits, per-tick slew rate and torque-speed curve still apply.
  bounds = {"ankle": 0.28, "shoulder": 0.65, "elbow": 0.65}
  bound = targets.new_tensor(
    [bounds.get(name.split("_")[1], 0.45) for name in robot.joint_names]
  )
  mean = targets.new_zeros((cfg.knots, env.action_dim))
  std = (bound * 0.55).expand_as(mean).clone()
  top: list[Candidate] = []
  control = None
  cfg.output_dir.mkdir(exist_ok=True, parents=True)
  for generation in range(cfg.generations):
    knots = (
      mean
      + std
      * torch.randn((cfg.population, *mean.shape), generator=generator, device=device)
    ).clamp(-bound, bound)
    knots[0].zero_()
    if cfg.native_seed_dir is not None:
      # Half the proposals keep the early roll intact and adjust its release.
      # The other half can also change the approach from a different floor pose.
      knots[::2, : cfg.knots // 2].zero_()
    if generation:
      knots[1].copy_(mean)
      knots[2].copy_(torch.from_numpy(top[0].knots).to(device))
    scores, longest, actions = roll(env, row, targets, nominal, knots, cfg.settle_steps)
    if not torch.isfinite(scores).all():
      raise FloatingPointError(
        f"Nonfinite ranking on row {row}, generation {generation + 1}"
      )
    elite = knots.index_select(0, scores.topk(max(2, cfg.population // 8)).indices)
    mean = elite.mean(0)
    std = elite.std(0, unbiased=False).clamp_min(0.10 * bound)

    # Only transfer shortlisted controls to host. Deduplicate repeated CEM elites
    # across generations so CPU verification gets distinct physical proposals.
    shortlist = (
      scores[1:].topk(min(cfg.population - 1, cfg.candidate_count + 2)).indices + 1
    )
    if control is None:
      shortlist = torch.cat((torch.zeros_like(shortlist[:1]), shortlist))
    selected = [
      Candidate(float(score), int(dwell), sequence, offsets)
      for score, dwell, sequence, offsets in zip(
        *(
          value.index_select(0, shortlist).cpu().numpy()
          for value in (scores, longest, actions, knots)
        ),
        strict=True,
      )
    ]
    if control is None:
      control = selected.pop(0)
    pool = [*top, *selected]
    top = []
    for item in sorted(pool, key=lambda x: x.score, reverse=True):
      if np.any(item.knots) and not any(
        np.array_equal(item.knots, prev.knots) for prev in top
      ):
        top.append(item)
      if len(top) == cfg.candidate_count:
        break
    print(
      json.dumps(
        {
          "rank": rank,
          "start_index": row,
          "generation": generation + 1,
          "best_ready_steps": max(item.longest for item in [control, *top]),
          "nominal_ready_steps": control.longest,
        }
      ),
      flush=True,
    )
  candidates = [control, *top]
  with (cfg.output_dir / f"rank{rank}_start{row}.npz").open("xb") as stream:
    np.savez_compressed(
      stream,
      actions=np.stack([c.actions for c in candidates]),
      score=np.array([c.score for c in candidates]),
      longest_ready_steps=np.array([c.longest for c in candidates]),
      start_indices=np.full(len(candidates), row),
      is_nominal=np.arange(len(candidates)) == 0,
      starts_sha256=digest(cfg.starts),
      demo_sha256=demo_sha,
      asset_sha256=robot.asset_sha256,
      fps=50,
      seed=seed,
      **seed_metadata,
    )


if __name__ == "__main__":
  search(tyro.cli(Config))
