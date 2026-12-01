"""Probe candidate Q1 floor-to-crouch commands without resetting at handoff."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor

from supermimic.data import load_q1_qpos
from supermimic.recovery_crouch import supported_crouch
from supermimic.recovery_env import TARGET_STEP_RAD, RecoveryEnv
from supermimic.recovery_ppo import ActorCritic
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_support import crouch_support_diagnostics
from supermimic.recovery_train import checkpoint_on
from supermimic.robot import Q1Robot


def latent_for_target(env: RecoveryEnv, target: Tensor) -> Tensor:
  simulator = env.simulator
  previous = (
    env.robot.default_q
    + simulator.context[:, env.robot.context_layout.motor_offset]
    + simulator.action_scale * simulator.last_action
  )
  return ((target - previous) / TARGET_STEP_RAD).clamp(-0.99, 0.99).atanh()


@torch.inference_mode()
def probe(args: argparse.Namespace) -> None:
  torch.set_num_threads(args.cpu_threads)
  robot = Q1Robot(args.robot_xml)
  starts = RecoveryStarts.load(args.starts, robot, "cpu")
  indices = starts.pool((args.start_class,))
  if args.start_index is not None:
    indices = indices[indices == args.start_index]
    if not len(indices):
      raise ValueError("The requested index is missing from the selected pose class")
  if args.motion:
    targets = torch.from_numpy(load_q1_qpos(args.motion, robot)[:, 7:]).float()
  else:
    targets = None
  payload = checkpoint_on(args.checkpoint, robot, "cpu")
  if payload.get("goal", "stand") != "stand":
    raise ValueError("The handoff controller must be trained to stand")
  hold_steps = payload["stand_steps"]
  actor_steps = payload["episode_steps"]
  env = RecoveryEnv(
    robot,
    starts,
    len(indices),
    "cpu",
    episode_steps=args.prefix_steps + actor_steps,
    stand_steps=hold_steps,
  )
  model = ActorCritic(
    env.actor_obs_dim, env.critic_obs_dim, env.action_dim, payload["hidden"]
  )
  model.load_state_dict(payload["model"])
  model.eval()
  prefix_model = None
  if args.prefix_checkpoint is not None:
    front = checkpoint_on(args.prefix_checkpoint, robot, "cpu")
    if front.get("goal") != "crouch":
      raise ValueError("The prefix checkpoint must be trained to reach crouch")
    prefix_model = ActorCritic(
      env.actor_obs_dim, env.critic_obs_dim, env.action_dim, front["hidden"]
    )
    prefix_model.load_state_dict(front["model"])
    prefix_model.eval()
  ids = torch.arange(len(indices))
  obs, _ = env.reset(ids, indices)
  consecutive_crouch = torch.zeros_like(ids)
  longest_crouch = torch.zeros_like(ids)
  handoff_at = torch.zeros_like(ids)
  success_at = torch.zeros_like(ids)
  idle = torch.zeros(len(indices), env.action_dim)
  peak_prefix_height = env.simulator.qpos[:, 2].clone()
  support_at_handoff: list[dict | None] = [None] * len(indices)
  for step in range(1, args.prefix_steps + actor_steps + 1):
    handed_off = handoff_at > 0
    if step > args.prefix_steps:
      prefix_action = idle
    elif prefix_model is not None:
      prefix_action = prefix_model.deterministic(obs)
    elif targets is not None:
      prefix_action = latent_for_target(env, targets[min(step - 1, len(targets) - 1)])
    else:
      prefix_action = idle
    obs, _, _, stand, _ = env.step(
      torch.where(handed_off[:, None], model.deterministic(obs), prefix_action)
    )
    success_at = torch.where(
      stand & handed_off & (success_at == 0) & (step <= handoff_at + actor_steps),
      step,
      success_at,
    )
    if step <= args.prefix_steps:
      peak_prefix_height = torch.where(
        handed_off,
        peak_prefix_height,
        torch.maximum(peak_prefix_height, env.simulator.qpos[:, 2]),
      )
      consecutive_crouch = torch.where(
        supported_crouch(env, env.simulator.state()) & ~handed_off,
        consecutive_crouch + 1,
        0,
      )
      longest_crouch = torch.maximum(longest_crouch, consecutive_crouch)
      newly_ready = (consecutive_crouch == args.crouch_hold_steps) & ~handed_off
      handoff_at = torch.where(newly_ready, step, handoff_at)
      # Demand a fresh full stand monitor during the learned controller phase.
      env.stand_count[newly_ready] = 0
      if args.support_at_handoff:
        for world in newly_ready.nonzero(as_tuple=True)[0].tolist():
          support_at_handoff[world] = asdict(crouch_support_diagnostics(env, world))
    finished = (success_at > 0) | (
      (handoff_at > 0) & (step >= handoff_at + actor_steps)
    )
    finished |= (handoff_at == 0) & (step >= args.prefix_steps)
    if bool(finished.all()):
      break

  report = {
    "start_class": args.start_class,
    "motion": str(args.motion) if args.motion else None,
    "prefix_checkpoint": str(args.prefix_checkpoint)
    if args.prefix_checkpoint
    else None,
    "trials": len(indices),
    "crouch_handoffs": int((handoff_at > 0).sum()),
    "standing_successes": int((success_at > 0).sum()),
    "handoff_steps": handoff_at.tolist(),
    "longest_supported_crouch_steps": longest_crouch.tolist(),
    "peak_prefix_pelvis_height_m": peak_prefix_height.tolist(),
  }
  if args.support_at_handoff:
    report["support_at_handoff"] = support_at_handoff
  if args.output:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
      stream.write(json.dumps(report, indent=2) + "\n")
  print(json.dumps(report))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("robot-xml", "starts", "checkpoint"):
    parser.add_argument(f"--{name}", type=Path, required=True)
  prefix = parser.add_mutually_exclusive_group()
  prefix.add_argument(
    "--motion", type=Path, help="Named 50 Hz Q1 trajectory for joint targets"
  )
  prefix.add_argument(
    "--prefix-checkpoint", type=Path, help="A learned floor-to-crouch policy"
  )
  parser.add_argument("--output", type=Path)
  parser.add_argument(
    "--support-at-handoff",
    action="store_true",
    help="Include measured foot loads and planar balance at handoff",
  )
  parser.add_argument("--start-class", default="face_up")
  parser.add_argument(
    "--start-index", type=int, help="Test only this index from the selected class"
  )
  parser.add_argument("--prefix-steps", type=int, default=200)
  parser.add_argument("--crouch-hold-steps", type=int, default=5)
  parser.add_argument("--cpu-threads", type=int, default=4)
  args = parser.parse_args()
  if not 1 <= args.crouch_hold_steps <= args.prefix_steps or args.cpu_threads < 1:
    parser.error("Require a positive crouch hold no longer than the prefix")
  if args.output and args.output.exists():
    parser.error(f"Output already exists: {args.output}")
  probe(args)


if __name__ == "__main__":
  main()
