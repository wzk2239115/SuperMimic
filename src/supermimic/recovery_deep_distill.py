"""Fit a reference-conditioned Q1 ankle feedback policy in simulation."""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
from torch import Tensor

from supermimic.checkpoint import atomic_save
from supermimic.recovery_deep_teacher import (
  DeepSupportTeacher,
  deep_support_demonstrations,
  export_deep_support_demonstrations,
)
from supermimic.recovery_env import TARGET_STEP_RAD, RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot

FORMAT = "supermimic-q1-deep-support-feedback-v1"
MAX_CORRECTION_RAD = 0.25


@dataclass
class Config:
  robot_xml: Path
  starts: Path
  heldout: Path
  output_dir: Path
  cpu_threads: int = 4


def digest(path: Path) -> str:
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def ankle_indices(env: RecoveryEnv) -> Tensor:
  return torch.tensor(
    [
      [
        env.robot.joint_names.index(f"{side}_ankle_{axis}_joint")
        for side in ("left", "right")
      ]
      for axis in ("pitch", "roll")
    ],
    device=env.device,
  )


def feedback_inputs(
  observation: Tensor, command: Tensor, action_dim: int
) -> tuple[Tensor, Tensor]:
  # Command = phase descriptor, joint reference (rad), pitch reference (rad), gain.
  joint_ref = command[..., 4 : 4 + action_dim]
  pitch_ref, phase_gain = command[..., 4 + action_dim :].unbind(dim=-1)
  gyro, gravity = observation[..., 2 * action_dim : 2 * action_dim + 6].split(3, dim=-1)
  pitch_error = torch.atan2(gravity[..., 0], -gravity[..., 2]) - pitch_ref
  roll_error = torch.atan2(-gravity[..., 1], -gravity[..., 2])
  tilt = torch.stack((pitch_error, roll_error), dim=-1)
  speed = gyro[..., [1, 0]]
  return joint_ref, torch.stack((phase_gain[..., None] * tilt, speed), dim=-1)


def fit_feedback(
  env: RecoveryEnv, observations: Tensor, commands: Tensor, desired_targets: Tensor
) -> tuple[Tensor, list[int]]:
  if not len(observations):
    raise ValueError("Feedback fitting needs complete demonstration trajectories")
  reference, inputs = feedback_inputs(observations, commands, env.action_dim)
  ankles = ankle_indices(env)
  lower, upper = env.robot.joint_limits[ankles].unbind(dim=-1)
  target = desired_targets[:, ankles]
  corrections = target - reference[:, ankles]
  # The saturated targets have only interval labels. Fit on the observable linear part.
  linear = (
    (corrections.abs() < MAX_CORRECTION_RAD - 1e-4)
    & (target > lower + 1e-4)
    & (target < upper - 1e-4)
  ).all(dim=-1)
  weights, samples = [], []
  for axis, active in enumerate(linear.T):
    design = inputs[active, axis].double()
    expected = corrections[active, axis].mean(dim=-1).double()
    if len(design) < 2 or int(torch.linalg.matrix_rank(design)) != 2:
      raise ValueError("Demonstrations do not excite both ankle feedback inputs")
    fit = torch.linalg.lstsq(design, expected)
    weights.append(fit.solution.to(inputs))
    samples.append(len(design))
  return torch.stack(weights), samples


def load_deep_support_policy(
  env: RecoveryEnv, checkpoint: Path
) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
  payload = torch.load(checkpoint, map_location=env.device, weights_only=True)
  if payload["format"] != FORMAT or payload["asset_sha256"] != env.robot.asset_sha256:
    raise ValueError("Deep-support checkpoint does not match the Q1 simulation model")
  weights = payload["ankle_feedback_weights"]
  if weights.shape != (2, 2) or not torch.isfinite(weights).all():
    raise ValueError("Invalid Q1 ankle feedback weights")
  ankles = ankle_indices(env)
  lower, upper = env.robot.joint_limits.T

  @torch.no_grad()
  def policy(
    observation: Tensor, command: Tensor, previous_target_rad: Tensor
  ) -> Tensor:
    reference, inputs = feedback_inputs(observation, command, env.action_dim)
    correction = (
      (inputs * weights).sum(dim=-1).clamp(-MAX_CORRECTION_RAD, MAX_CORRECTION_RAD)
    )
    target = reference.clone()
    target[:, ankles] += correction[..., None]
    target.clamp_(lower, upper)
    return ((target - previous_target_rad) / TARGET_STEP_RAD).clamp(-0.99, 0.99).atanh()

  return policy


def run(cfg: Config) -> None:
  if cfg.cpu_threads < 1:
    raise ValueError("Deep-support distillation needs a positive CPU thread count")
  starts_digest, heldout_digest = digest(cfg.starts), digest(cfg.heldout)
  if starts_digest == heldout_digest:
    raise ValueError("Use different training and held-out start banks")
  started = time.monotonic()
  torch.set_num_threads(cfg.cpu_threads)
  robot = Q1Robot(cfg.robot_xml).to("cpu")
  starts = RecoveryStarts.load(cfg.starts, robot, "cpu")
  heldout = RecoveryStarts.load(cfg.heldout, robot, "cpu")
  train_teacher = DeepSupportTeacher.load(cfg.starts, starts, "cpu")
  eval_teacher = train_teacher.for_starts(heldout)
  env = RecoveryEnv(robot, starts, len(starts.states), "cpu", episode_steps=1500)
  eval_env = RecoveryEnv(robot, heldout, len(heldout.states), "cpu", episode_steps=1500)
  cfg.output_dir.mkdir(parents=True, exist_ok=False)

  demos = deep_support_demonstrations(env, train_teacher)
  weights, sample_counts = fit_feedback(
    env, demos.observations, demos.commands, demos.reference_targets
  )
  export_deep_support_demonstrations(cfg.output_dir / "teacher_train.npz", demos)
  print(json.dumps({"teacher_train": demos.summary()}), flush=True)
  checkpoint = cfg.output_dir / "deep_support_policy.pt"
  atomic_save(
    {
      "format": FORMAT,
      "asset_sha256": robot.asset_sha256,
      "reference_bank_sha256": starts_digest,
      "ankle_feedback_weights": weights,
    },
    checkpoint,
  )
  heldout_expert = deep_support_demonstrations(
    eval_env, eval_teacher, collect_frames=False
  )
  heldout_policy = deep_support_demonstrations(
    eval_env,
    eval_teacher,
    policy=load_deep_support_policy(eval_env, checkpoint),
    collect_frames=False,
  )
  result = {
    "checkpoint": str(checkpoint),
    "reference_bank": str(cfg.starts),
    "heldout_bank": str(cfg.heldout),
    "fit_samples_pitch_roll": sample_counts,
    "ankle_feedback_weights": weights.tolist(),
    "elapsed_seconds": time.monotonic() - started,
    "teacher_train": demos.summary(),
    "teacher_heldout": heldout_expert.summary(),
    "policy_heldout": heldout_policy.summary(),
  }
  (cfg.output_dir / "eval.json").write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result), flush=True)


def main() -> None:
  run(tyro.cli(Config))


if __name__ == "__main__":
  main()
