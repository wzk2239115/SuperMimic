"""Search whole-body Q1 joint target sequences in batched simulation."""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from torch import Tensor

from supermimic.data import load_q1_qpos
from supermimic.recovery_deep_teacher import DeepSupportTeacher
from supermimic.recovery_env import TARGET_STEP_RAD, RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot, normalize_quat, quat_apply, quat_inverse


@dataclass
class Config:
  robot_xml: Path
  starts: Path
  deep_starts: Path
  output_dir: Path
  device: str = "cuda"
  population: int = 128
  generations: int = 8
  steps: int = 150
  candidate_count: int = 3
  cpu_threads: int = 1
  max_seconds: int = 235
  motion_root: Path = Path("datasets/train_50hz/motion_lafan")
  start_indices: tuple[int, ...] = ()
  seed: int = 11


class JointSearch:
  def __init__(self, env: RecoveryEnv, deep: DeepSupportTeacher, motion_root: Path):
    self.env = env
    robot, device = env.robot, env.device
    self.ankles = tuple(
      [
        robot.joint_names.index(f"{side}_ankle_{axis}_joint")
        for side in ("left", "right")
      ]
      for axis in ("pitch", "roll")
    )
    self.mass = torch.as_tensor(
      robot.model.body_mass, dtype=torch.float32, device=device
    )
    self.mass /= self.mass.sum()
    self.local_com = torch.as_tensor(
      robot.model.body_ipos, dtype=torch.float32, device=device
    )
    self.feet = [
      robot.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")
    ]
    self.sole = torch.tensor([0.0225, 0, -0.0391], device=device)
    self.lower, self.upper = robot.joint_limits.T
    self.goal_index = deep.route[0]
    self.goal = deep.target[self.goal_index]
    self.goal_pitch = deep.pitch[self.goal_index]
    self.goal_gain = deep.gain[self.goal_index]
    self.leg_ids = list(range(12))
    self.arm_ids = [
      i
      for i, name in enumerate(robot.joint_names)
      if "shoulder" in name or "elbow" in name
    ]
    self.joint_noise = self.goal.new_tensor(
      [0.80 if i in self.arm_ids else 0.48 for i in range(env.action_dim)]
    )
    self.joint_noise[self.ankles[0]] = 0.32
    self.joint_noise[self.ankles[1]] = 0.25
    self.knees = tuple(
      robot.joint_names.index(f"{side}_knee_joint") for side in ("left", "right")
    )
    self.joint_noise[list(self.knees)] = 0.70
    self.priors = self.motion_priors(motion_root)
    self.noise = (
      self.joint_noise[None] * self.goal.new_tensor([1.0, 1.0, 0.73, 0.28])[:, None]
    )

  def motion_priors(self, root: Path) -> dict[str, Tensor]:
    """Seed the search with retargeted joint angles; physics still decides feasibility."""
    robot = self.env.robot
    up = load_q1_qpos(root / "complex_motion/fallAndGetUp2_subject2.npz", robot)
    down = load_q1_qpos(root / "singularity/fallAndGetUp1_subject4.npz", robot)
    stages = {
      "face_up": self.goal.new_tensor(up[[5768, 5803, 5833], 7:29]),
      "face_down": self.goal.new_tensor(down[[807, 848, 888], 7:29]),
      "left_side": self.goal.new_tensor(down[[775, 818, 865], 7:29]),
    }
    mirror, signs = [], []
    for name in robot.joint_names:
      if name.startswith("left_"):
        paired = "right_" + name[5:]
      elif name.startswith("right_"):
        paired = "left_" + name[6:]
      else:
        paired = name
      mirror.append(robot.joint_names.index(paired))
      signs.append(-1 if "roll" in name or "yaw" in name else 1)
    stages["right_side"] = stages["left_side"][:, mirror] * self.goal.new_tensor(signs)
    return stages

  def initial_knots(self, q: Tensor, stage: str) -> Tensor:
    if not stage.startswith("prop_"):
      prior = self.priors.get(stage, self.priors["face_up"])
      return torch.cat((prior, self.goal[None]))
    # Preserve the applied hand prop while tucking the legs under the body.
    first = q.lerp(self.goal, 0.45)
    second = q.lerp(self.goal, 0.75)
    first[self.arm_ids] = q[self.arm_ids]
    second[self.arm_ids] = q[self.arm_ids]
    return torch.stack((first, second, self.goal, self.goal))

  def predicted_balance(self, state: Tensor) -> tuple[Tensor, Tensor]:
    position, rotation, velocity, angular_velocity = self.env.robot.kinematics(state)
    offset = quat_apply(rotation, self.local_com)
    mass = self.mass[:, None]
    com = ((position + offset) * mass).sum(dim=1)
    speed = ((velocity + torch.linalg.cross(angular_velocity, offset)) * mass).sum(
      dim=1
    )
    feet = position[:, self.feet] + quat_apply(rotation[:, self.feet], self.sole)
    center = feet.mean(dim=1)
    horizon = ((com[:, 2] - center[:, 2]).clamp_min(0.05) / 9.81).sqrt()
    error = (com[:, :2] + speed[:, :2] * horizon[:, None] - center[:, :2]).norm(dim=-1)
    return error, speed[:, :2].norm(dim=-1)

  @torch.no_grad()
  def roll(
    self, start: int, knots: Tensor, timing: Tensor, steps: int
  ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    env, robot, simulator = self.env, self.env.robot, self.env.simulator
    ids = torch.arange(env.num_envs, device=env.device)
    env.reset(ids, torch.full_like(ids, start))
    zero = robot.default_q + simulator.context[:, robot.context_layout.motor_offset]
    curve = torch.cat(
      ((zero + simulator.action_scale * simulator.last_action)[:, None], knots), dim=1
    )
    actions = curve.new_empty((env.num_envs, steps, env.action_dim))
    best = torch.zeros_like(timing)
    stable_run = torch.zeros_like(ids)
    longest = torch.zeros_like(ids)
    tail_score = torch.zeros_like(timing)
    move_duration = timing * (steps - 36)
    for tick in range(steps):
      progress = ((tick + 1) / move_duration * 4).clamp_max(4)
      index = progress.long().clamp_max(3)
      u = progress - index
      q_target = curve[ids, index].lerp(
        curve[ids, index + 1], (u.square() * (3 - 2 * u))[:, None]
      )
      if tick >= int((steps - 36) * 0.28):
        state = simulator.state()
        rotation = quat_inverse(normalize_quat(state[:, 3:7]))
        gravity = quat_apply(rotation, robot.gravity_direction)
        gyro = quat_apply(rotation, state[:, 32:35])
        corrections = (
          self.goal_gain
          * (torch.atan2(gravity[:, 0], -gravity[:, 2]) - self.goal_pitch)
          + 0.05 * gyro[:, 1],
          self.goal_gain * torch.atan2(-gravity[:, 1], -gravity[:, 2])
          + 0.05 * gyro[:, 0],
        )
        ramp = (progress - 3).clamp(0, 1)
        for joints, correction in zip(self.ankles, corrections, strict=True):
          q_target[:, joints] += (correction.clamp(-0.25, 0.25) * ramp)[:, None]
      previous = zero + simulator.action_scale * simulator.last_action
      delta = q_target.clamp(self.lower, self.upper) - previous
      command = (delta / TARGET_STEP_RAD).clamp(-0.99, 0.99).atanh()
      actions[:, tick] = command
      env.step(command)
      state = simulator.state()
      both_feet = env.support_contacts[:, :2].all(dim=-1)
      feet_only = both_feet & ~env.support_contacts[:, 2]
      double_contact = both_feet.to(state.dtype)
      if tick % 3 == 0:
        error, horizontal_speed = self.predicted_balance(state)
      height, torso_cos = (
        state[:, 2],
        1 - 2 * normalize_quat(state[:, 3:7])[:, 1:3].square().sum(dim=-1),
      )
      velocity = state[:, 29:32].norm(dim=-1)
      gyro_norm = state[:, 32:35].norm(dim=-1)
      pose_error = (state[:, 7:19] - self.goal[self.leg_ids]).abs().mean(dim=-1)
      near = (1 - error / 0.25).clamp(0, 1)
      posture = ((height - 0.06) / 0.13).clamp(0, 1) * torso_cos.clamp(0, 1)
      score = (
        posture
        + 0.9 * double_contact
        + 0.5 * feet_only
        + near * (0.4 + 1.4 * double_contact)
      )
      score -= (
        0.40 * velocity.clamp_max(2) + 0.09 * gyro_norm.clamp_max(6) + 0.20 * pose_error
      )
      best = torch.maximum(best, score)
      approximation = (
        feet_only
        & (height >= 0.145)
        & (height <= 0.37)
        & (torso_cos >= 0.80)
        & (velocity <= 0.18)
        & (horizontal_speed <= 0.09)
        & (gyro_norm <= 0.50)
        & (error <= 0.070)
        & (state[:, 35:57].abs().amax(dim=-1) <= 1.20)
      )
      stable_run = torch.where(approximation, stable_run + 1, 0)
      longest = torch.maximum(stable_run, longest)
      if tick >= steps - 25:
        tail_score += score / 25
    ranking = 0.5 * best + tail_score + 0.08 * longest.clamp_max(50) + 0.12 * stable_run
    return (
      ranking.nan_to_num(nan=-1e6, neginf=-1e6, posinf=-1e6),
      actions,
      stable_run,
      longest,
    )


def assigned_indices(starts: RecoveryStarts, rank: int, world_size: int) -> list[int]:
  labels = [starts.labels[i] for i in starts.class_ids.cpu().tolist()]
  groups = (
    "prop_centered",
    "prop_landing",
    "prop_early",
    "face_up",
    "face_down",
    "left_side",
    "right_side",
    "folded",
    "other",
  )
  pools = [[i for i, label in enumerate(labels) if label == group] for group in groups]
  pools = [pool for pool in pools if pool]
  order = [
    pool[i]
    for i in range(max(map(len, pools), default=0))
    for pool in pools
    if i < len(pool)
  ]
  return order[rank::world_size]


@torch.no_grad()
def search(cfg: Config) -> None:
  if (
    min(
      cfg.population,
      cfg.generations,
      cfg.cpu_threads,
      cfg.candidate_count,
      cfg.max_seconds,
    )
    < 1
    or cfg.population < 8
    or cfg.steps < 90
  ):
    raise ValueError("Need at least 8 candidates per generation and 90 rollout steps")
  started = time.monotonic()
  rank = int(os.environ.get("LOCAL_RANK", 0))
  world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
  torch.set_num_threads(cfg.cpu_threads)
  device = f"cuda:{rank}" if cfg.device == "cuda" else cfg.device
  if device.startswith("cuda"):
    torch.cuda.set_device(device)
  rng = torch.Generator(device=device).manual_seed(cfg.seed + rank)
  robot = Q1Robot(cfg.robot_xml).to(device)
  starts = RecoveryStarts.load(cfg.starts, robot, device)
  deep_starts = RecoveryStarts.load(cfg.deep_starts, robot, device)
  teacher = DeepSupportTeacher.load(cfg.deep_starts, deep_starts, device)
  indices = (
    list(cfg.start_indices[rank::world_size])
    if cfg.start_indices
    else assigned_indices(starts, rank, world_size)
  )
  if not indices:
    return
  if min(indices) < 0 or max(indices) >= len(starts.states):
    raise ValueError("Search start index out of range")
  with np.load(cfg.starts, allow_pickle=False) as bank:
    lengths = bank.get("prefix_lengths", np.zeros(len(starts.states), dtype=int))
    prefixes = bank.get("prefix_actions", np.empty((0, 22), dtype=np.float32))
  env = RecoveryEnv(
    robot,
    starts,
    cfg.population,
    device,
    episode_steps=cfg.steps,
    stand_steps=min(100, cfg.steps),
  )
  optimizer = JointSearch(env, teacher, cfg.motion_root)
  cfg.output_dir.mkdir(parents=True, exist_ok=True)
  for index in indices:
    stage = starts.labels[int(starts.class_ids[index])]
    q = (
      env.start_targets[index]
      if env.start_targets is not None
      else starts.states[index, 7:29]
    )
    mean = optimizer.initial_knots(q, stage)
    spread = optimizer.noise.clone()
    timing_center = mean.new_tensor(0.62 if stage.startswith("prop_") else 0.94)
    timing_spread = mean.new_tensor(0.22)
    best_score = mean.new_empty((0,))
    best_actions = mean.new_empty((0, cfg.steps, 22))
    for generation in range(cfg.generations):
      samples = mean + spread * torch.randn(
        (cfg.population, *mean.shape), generator=rng, device=device
      )
      timing = (
        timing_center
        + timing_spread * torch.randn(cfg.population, generator=rng, device=device)
      ).clamp(0.38, 1.13)
      samples[0] = mean
      timing[0] = timing_center
      samples.clamp_(optimizer.lower, optimizer.upper)
      scores, actions, held, longest = optimizer.roll(index, samples, timing, cfg.steps)
      elite = scores.topk(max(2, cfg.population // 8)).indices
      mean = samples[elite].mean(dim=0)
      spread = samples[elite].std(dim=0).maximum(optimizer.noise * 0.14)
      timing_center = timing[elite].mean()
      timing_spread = timing[elite].std().clamp_min(0.025)
      combined = torch.cat((best_score, scores))
      best_score, top = combined.topk(min(cfg.candidate_count, len(combined)))
      best_actions = torch.cat((best_actions, actions))[top]
      elapsed = time.monotonic() - started
      print(
        json.dumps(
          {
            "rank": rank,
            "start_index": index,
            "pose_class": stage,
            "generation": generation + 1,
            "best_score": float(best_score[0]),
            "best_final_contact_proxy_steps": int(held.max()),
            "best_window_contact_proxy_steps": int(longest.max()),
            "elapsed_seconds": elapsed,
          }
        ),
        flush=True,
      )
      if elapsed >= cfg.max_seconds:
        break
    seq = best_actions.cpu().numpy()
    length = int(lengths[index])
    count = len(seq)
    if length:
      prior = np.broadcast_to(prefixes[:length], (count, length, 22))
      seq = np.concatenate((prior, seq), axis=1)
    with (cfg.output_dir / f"rank{rank}_start{index}.npz").open("xb") as stream:
      np.savez_compressed(
        stream,
        actions=seq,
        score=best_score.cpu().numpy(),
        start_indices=np.full(count, 0 if length else index),
        search_start_indices=np.full(count, index),
        fps=50,
        asset_sha256=robot.asset_sha256,
      )
    if time.monotonic() - started >= cfg.max_seconds:
      break


if __name__ == "__main__":
  search(tyro.cli(Config))
