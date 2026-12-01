"""Evaluate a Q1 micro-lift policy from an uninterrupted floor trajectory."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from supermimic.recovery_bridge_eval import (
  Candidate,
  SupportMeter,
  load_candidates,
  replay_bridge,
)
from supermimic.recovery_deep_distill import digest, load_deep_support_policy
from supermimic.recovery_deep_teacher import DeepSupportTeacher
from supermimic.recovery_micro_lift import MicroLiftRecoveryEnv
from supermimic.recovery_ppo import ActorCritic
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_train import checkpoint_on
from supermimic.robot import Q1Robot


@dataclass
class Config:
  robot_xml: Path
  starts: Path
  candidate: Path
  heldout: Path
  checkpoint: Path
  output: Path
  candidate_row: int = 0
  deep_starts: Path | None = None
  deep_checkpoint: Path | None = None
  trace_dir: Path | None = None
  max_starts: int = 6
  cpu_threads: int = 3
  capture_margin_m: float = 0.005


def support_metrics(meter: SupportMeter) -> dict:
  sample = asdict(meter.read())
  transform = meter.scratch.xmat[meter.torso].reshape(3, 3)
  sample["torso_pitch_deg"] = math.degrees(
    math.atan2(-transform[2, 0], math.hypot(transform[1, 0], transform[0, 0]))
  )
  return sample


def heldout_steps(path: Path, candidate: Candidate, limit: int) -> list[int]:
  with np.load(path, allow_pickle=False) as archive:
    steps = archive["source_steps"]
    count = len(archive["qpos"])
    if (
      archive["fps"].item() != 50
      or archive["source_candidate_row"].item() != candidate.row
      or archive["source_start_index"].item() != candidate.start_index
    ):
      raise ValueError(f"{path}: held-out provenance conflicts with the candidate")
  if (
    steps.shape != (count,)
    or not np.issubdtype(steps.dtype, np.integer)
    or not count
    or np.any(steps < 1)
    or np.any(steps > len(candidate.actions))
    or len(np.unique(steps)) != count
  ):
    raise ValueError(
      f"{path}: expected distinct source steps inside the candidate prefix"
    )
  ordered = np.sort(steps)
  selected = np.linspace(0, len(ordered) - 1, min(limit, len(ordered)), dtype=int)
  return [int(ordered[index]) for index in selected]


@torch.no_grad()
def run(cfg: Config) -> None:
  if cfg.max_starts < 1 or cfg.cpu_threads < 1 or cfg.candidate_row < 0:
    raise ValueError("Evaluation requires a nonnegative row and positive sample count")
  if not math.isfinite(cfg.capture_margin_m) or cfg.capture_margin_m < 0:
    raise ValueError("Capture margin must be finite and nonnegative")
  if (cfg.deep_starts is None) != (cfg.deep_checkpoint is None):
    raise ValueError(
      "Provide both deep-starts and deep-checkpoint to evaluate standing"
    )
  if cfg.output.exists():
    raise FileExistsError(cfg.output)
  torch.set_num_threads(cfg.cpu_threads)
  robot = Q1Robot(cfg.robot_xml).to("cpu")
  starts = RecoveryStarts.load(cfg.starts, robot, "cpu")
  heldout = RecoveryStarts.load(cfg.heldout, robot, "cpu")
  if heldout.joint_targets is None:
    raise ValueError("Held-out source states must include captured actuator targets")
  heldout_targets = heldout.joint_targets
  candidates = load_candidates((cfg.candidate,), starts, robot)
  candidate = next((c for c in candidates if c.row == cfg.candidate_row), None)
  if candidate is None:
    raise ValueError(
      f"Candidate row {cfg.candidate_row} does not exist in {cfg.candidate}"
    )
  steps = heldout_steps(cfg.heldout, candidate, cfg.max_starts)
  with np.load(cfg.heldout, allow_pickle=False) as archive:
    heldout_qvel = archive["qvel"].copy()
    step_rows = {int(step): row for row, step in enumerate(archive["source_steps"])}

  payload = checkpoint_on(cfg.checkpoint, robot, "cpu")
  if payload.get("goal") != "micro_lift":
    raise ValueError("Expected a micro_lift recovery checkpoint")
  if payload["starts_sha256"] == digest(cfg.heldout):
    raise ValueError("Use a source-step bank that was held out from PPO training")
  phase_limit = int(payload["episode_steps"])
  goal_steps = int(payload["stand_steps"])
  if not 1 <= goal_steps <= phase_limit:
    raise ValueError("Invalid micro-lift dwell or phase limit in checkpoint")
  env = MicroLiftRecoveryEnv(
    robot,
    starts,
    1,
    "cpu",
    episode_steps=len(candidate.actions) + phase_limit + 1500,
    stand_steps=goal_steps,
    min_height_m=float(payload["micro_lift_min_height_m"]),
    max_height_m=float(payload["micro_lift_max_height_m"]),
    balance_weight=float(payload["micro_lift_balance_weight"]),
  )
  learner = ActorCritic(env.actor_obs_dim, env.critic_obs_dim, 22, payload["hidden"])
  learner.load_state_dict(payload["model"])
  learner.eval()
  meter = SupportMeter(env)
  teacher = deep_policy = None
  if cfg.deep_starts is not None and cfg.deep_checkpoint is not None:
    deep = RecoveryStarts.load(cfg.deep_starts, robot, "cpu")
    teacher = DeepSupportTeacher.load(cfg.deep_starts, deep, "cpu")
    deep_payload = torch.load(
      cfg.deep_checkpoint, map_location="cpu", weights_only=True
    )
    if deep_payload.get("reference_bank_sha256") != digest(cfg.deep_starts):
      raise ValueError(
        "Deep-support checkpoint was fitted to a different reference bank"
      )
    deep_policy = load_deep_support_policy(env, cfg.deep_checkpoint)

  if cfg.trace_dir is not None:
    cfg.trace_dir.mkdir(parents=True, exist_ok=False)
  results = []
  ids = torch.zeros(1, dtype=torch.long)
  for step in steps:
    env.standing_goal = True
    obs, _ = env.reset(ids, torch.tensor([candidate.start_index]))
    qpos = [meter.live.qpos.copy()]
    contacts = [env._active_contacts()[0].numpy().copy()]
    for action in candidate.actions[:step]:
      obs, _, _, _, _ = env.step(action[None])
      qpos.append(meter.live.qpos.copy())
      contacts.append(env.support_contacts[0].numpy().copy())
    row = step_rows[step]
    if not (
      np.allclose(qpos[-1], heldout.states[row, :29].numpy(), rtol=0, atol=2e-6)
      and np.allclose(meter.live.qvel, heldout_qvel[row], rtol=0, atol=2e-5)
    ):
      raise ValueError(
        f"Held-out state does not match CPU prefix replay at step {step}"
      )
    target = (
      robot.default_q
      + env.simulator.context[0, robot.context_layout.motor_offset]
      + env.simulator.action_scale * env.simulator.last_action[0]
    )
    if not torch.allclose(target, heldout_targets[row], rtol=0, atol=2e-6):
      raise ValueError(f"Held-out actuator target does not match prefix step {step}")
    source_support = support_metrics(meter)
    env.standing_goal = False
    env.stand_count.zero_()
    trailing = longest = 0
    peak_height = float(qpos[-1][2])
    supported_peak_height = peak_height
    first_contact_loss = None
    status = "phase_timeout"
    for tick in range(1, phase_limit + 1):
      obs, _, _, _, _ = env.step(learner.deterministic(obs))
      sample = meter.read()
      floor = env.support_contacts[0].numpy().copy()
      qpos.append(meter.live.qpos.copy())
      contacts.append(floor)
      peak_height = max(peak_height, sample.height_m)
      if (
        not floor[:2].all()
        or floor[2]
        or sample.other_contacts
        or min(sample.foot_load_bw) <= 0
      ):
        first_contact_loss = tick
        status = "lost_bilateral_only_contact"
        break
      supported_peak_height = max(supported_peak_height, sample.height_m)
      meets_goal = (
        int(env.stand_count[0]) > 0
        and sample.loaded
        and sample.capture_margin_m is not None
        and sample.capture_margin_m >= cfg.capture_margin_m
      )
      trailing = trailing + 1 if meets_goal else 0
      longest = max(longest, trailing)
      if trailing >= goal_steps:
        status = "goal_passed"
        break
    micro_steps = tick
    micro_passed = status == "goal_passed"
    result = {
      "source_step": step,
      "source_seconds": step / 50,
      "source_support": source_support,
      "micro_lift_passed": micro_passed,
      "micro_lift_status": status,
      "micro_lift_steps": micro_steps,
      "longest_micro_lift_steps": longest,
      "peak_micro_lift_pelvis_height_m": peak_height,
      "peak_bilateral_pelvis_height_m": supported_peak_height,
      "first_micro_lift_contact_loss_step": first_contact_loss,
      "micro_lift_end_support": support_metrics(meter),
      "stand_attempted": False,
      "stand_passed": False,
    }
    if micro_passed and teacher is not None and deep_policy is not None:
      env.standing_goal = True
      env.stand_count.zero_()
      result["stand_attempted"] = True
      result.update(
        replay_bridge(env, meter, teacher, deep_policy, obs, qpos, contacts)
      )
    if cfg.trace_dir is not None:
      trace = cfg.trace_dir / f"source_step_{step:03d}.npz"
      with trace.open("xb") as stream:
        np.savez_compressed(
          stream,
          qpos=np.asarray(qpos, dtype=np.float32),
          floor_contacts=np.asarray(contacts),
          fps=50.0,
          robot_name="q1_v3",
          root_quat_order="wxyz",
          robot_joint_names=np.asarray(robot.joint_names),
          prefix_steps=step,
          micro_lift_end_step=step + micro_steps,
          micro_lift_passed=micro_passed,
          stand_passed=result["stand_passed"],
          controller="cpu_continuous_micro_lift",
        )
      result["trace"] = str(trace)
    results.append(result)

  report = {
    "checkpoint": str(cfg.checkpoint),
    "source_candidate": str(cfg.candidate),
    "candidate_row": candidate.row,
    "original_start_index": candidate.start_index,
    "original_start_class": starts.labels[int(starts.class_ids[candidate.start_index])],
    "heldout_bank": str(cfg.heldout),
    "holdout_kind": "temporally_separated_steps_of_same_candidate",
    "evaluated_starts": len(results),
    "micro_lift_dwell_steps": goal_steps,
    "required_capture_margin_m": cfg.capture_margin_m,
    "micro_lift_passed": sum(int(x["micro_lift_passed"]) for x in results),
    "longest_micro_lift_steps": max(x["longest_micro_lift_steps"] for x in results),
    "best_supported_peak_pelvis_height_m": max(
      x["peak_bilateral_pelvis_height_m"] for x in results
    ),
    "contact_loss_episodes": sum(
      x["first_micro_lift_contact_loss_step"] is not None for x in results
    ),
    "stand_attempted": sum(int(x["stand_attempted"]) for x in results),
    "stand_passed": sum(int(x["stand_passed"]) for x in results),
    "results": results,
  }
  cfg.output.parent.mkdir(parents=True, exist_ok=True)
  with cfg.output.open("x", encoding="utf-8") as stream:
    stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
  print(json.dumps({k: v for k, v in report.items() if k != "results"}), flush=True)


def main() -> None:
  run(tyro.cli(Config))


if __name__ == "__main__":
  main()
