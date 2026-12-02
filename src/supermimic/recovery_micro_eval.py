"""Evaluate a Q1 micro-lift policy from an uninterrupted floor trajectory."""

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro

from supermimic.recovery_bridge_eval import (
  Candidate,
  Support,
  SupportMeter,
  load_candidates,
  replay_bridge,
)
from supermimic.recovery_crouch import _crouch_features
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
  checkpoint: Path
  output: Path
  heldout: Path | None = None
  auto_handoff: bool = False
  basin_steps: int = 10
  demo_output: Path | None = None
  candidate_row: int = 0
  deep_starts: Path | None = None
  deep_checkpoint: Path | None = None
  trace_dir: Path | None = None
  max_starts: int = 6
  cpu_threads: int = 3
  capture_margin_m: float = 0.005
  start_mode: Literal["replay", "reset"] = "replay"
  allow_training_bank: bool = False
  sample_seed: int | None = None


@dataclass
class Demonstration:
  """Aligned pre-step state and the exact latent command sent to this simulator."""

  env: MicroLiftRecoveryEnv
  meter: SupportMeter
  qpos: list[np.ndarray] = field(default_factory=list)
  qvel: list[np.ndarray] = field(default_factory=list)
  joint_targets: list[np.ndarray] = field(default_factory=list)
  observations: list[np.ndarray] = field(default_factory=list)
  actions: list[np.ndarray] = field(default_factory=list)
  phases: list[int] = field(default_factory=list)

  def record(self, phase: int, obs: torch.Tensor, action: torch.Tensor) -> None:
    target = current_target(self.env)
    self.qpos.append(self.meter.live.qpos.copy())
    self.qvel.append(self.meter.live.qvel.copy())
    self.joint_targets.append(target.numpy().copy())
    self.observations.append(obs[0].numpy().copy())
    self.actions.append(action[0].numpy().copy())
    self.phases.append(phase)

  def save(
    self,
    path: Path,
    candidate: Candidate,
    cfg: Config,
    stand_dwell: int,
    *,
    micro_variant: str | None = None,
    micro_reference_sha256: str | None = None,
    feedback_params: dict | None = None,
    floor_params: dict | None = None,
    floor_reference_sha256: str | None = None,
  ) -> None:
    if (floor_params is None) != (floor_reference_sha256 is None):
      raise ValueError(
        "Floor tracking provenance requires both parameters and a reference digest"
      )
    phases = np.asarray(self.phases, dtype=np.int32)
    names = np.asarray(["prefix", "micro_lift", "stand"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
      np.savez_compressed(
        stream,
        qpos=np.stack(self.qpos),
        qvel=np.stack(self.qvel),
        joint_target_rad=np.stack(self.joint_targets),
        actor_obs=np.stack(self.observations),
        actions=np.stack(self.actions),
        phase_ids=phases,
        pose_class=names[phases],
        robot_name="q1_v3",
        root_quat_order="wxyz",
        fps=50.0,
        robot_joint_names=np.asarray(self.env.robot.joint_names),
        asset_sha256=self.env.robot.asset_sha256,
        stand_passed=True,
        consecutive_standing_steps=stand_dwell,
        sample_alignment="pre_action",
        handoff_mode="live_support" if cfg.auto_handoff else "source_window",
        **({"micro_variant": micro_variant} if micro_variant is not None else {}),
        **(
          {"micro_reference_sha256": micro_reference_sha256}
          if micro_reference_sha256 is not None
          else {}
        ),
        **(
          {
            "feedback_params_json": json.dumps(
              feedback_params, sort_keys=True, allow_nan=False
            )
          }
          if feedback_params is not None
          else {}
        ),
        **(
          {
            "floor_params_json": json.dumps(
              floor_params, sort_keys=True, allow_nan=False
            ),
            "floor_reference_sha256": floor_reference_sha256,
          }
          if floor_params is not None
          else {}
        ),
        source_candidate=str(candidate.source),
        source_candidate_row=candidate.row,
        source_start_index=candidate.start_index,
        source_starts_sha256=digest(cfg.starts),
        source_candidate_sha256=digest(candidate.source),
        micro_checkpoint_sha256=digest(cfg.checkpoint),
        deep_checkpoint_sha256=digest(cfg.deep_checkpoint)
        if cfg.deep_checkpoint
        else "",
      )


def current_target(env: MicroLiftRecoveryEnv) -> torch.Tensor:
  robot = env.robot
  return (
    robot.default_q
    + env.simulator.context[0, robot.context_layout.motor_offset]
    + env.simulator.action_scale * env.simulator.last_action[0]
  )


def support_metrics(meter: SupportMeter) -> dict:
  sample = asdict(meter.read())
  transform = meter.scratch.xmat[meter.torso].reshape(3, 3)
  sample["torso_pitch_deg"] = math.degrees(
    math.atan2(-transform[2, 0], math.hypot(transform[1, 0], transform[0, 0]))
  )
  return sample


@dataclass(frozen=True)
class ReferenceStep:
  step: int
  row: int
  qpos: np.ndarray
  qvel: np.ndarray
  joint_target: torch.Tensor


def heldout_steps(path: Path, candidate: Candidate, limit: int) -> list[ReferenceStep]:
  with np.load(path, allow_pickle=False) as archive:
    steps = archive["source_steps"]
    qpos, qvel = archive["qpos"], archive["qvel"]
    targets = torch.from_numpy(archive["joint_target_rad"]).float()
    count = len(qpos)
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
  rows = np.argsort(steps)
  selected = rows[np.linspace(0, count - 1, min(limit, count), dtype=int)]
  return [
    ReferenceStep(int(steps[row]), int(row), qpos[row], qvel[row], targets[row])
    for row in selected
  ]


def failed_subgates(
  env: MicroLiftRecoveryEnv,
  sample: Support,
  supported: bool,
  capture_margin_m: float,
  *,
  geometry=None,
) -> dict[str, int]:
  state = env.simulator.state()
  _, upright, _ = _crouch_features(env, state)
  forward, lateral, width, _ = (
    env._balance_metrics(state) if geometry is None else geometry
  )
  loads = env.foot_load_bw[0]
  return {
    "bilateral_only_contact": int(not supported),
    "torso_upright": int(upright[0] < 0.88),
    "root_linear_speed": int(state[0, 29:32].norm() > 0.14),
    "root_angular_speed": int(state[0, 32:35].norm() > 0.35),
    "joint_speed": int(state[0, 35:57].abs().max() > 0.80),
    "approximate_feet_geometry": int(
      (forward[0].abs() > 0.065)
      | (lateral[0].abs() > (0.40 * width[0]).clamp(max=0.045))
      | (width[0] < 0.06)
    ),
    "training_foot_load": int((loads.min() < 0.10) | (loads.sum() < 0.65)),
    "actual_foot_load": int(not sample.loaded),
    "actual_capture_margin": int(
      sample.capture_margin_m is None or sample.capture_margin_m < capture_margin_m
    ),
  }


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
  if cfg.auto_handoff and (cfg.heldout is not None or cfg.start_mode != "replay"):
    raise ValueError(
      "Automatic handoff runs live from --starts; omit --heldout and use replay"
    )
  if cfg.basin_steps < 1:
    raise ValueError("The support-handoff dwell must be positive")
  if cfg.demo_output is not None:
    if (
      cfg.deep_checkpoint is None
      or cfg.start_mode != "replay"
      or cfg.sample_seed is not None
    ):
      raise ValueError(
        "Demonstrations require deterministic continuous replay and the standing teacher"
      )
    if not cfg.auto_handoff and cfg.max_starts != 1:
      raise ValueError(
        "Export one demonstration at a time with --max-starts 1 or --auto-handoff"
      )
    if cfg.demo_output.resolve() == cfg.output.resolve() or cfg.demo_output.exists():
      raise FileExistsError(cfg.demo_output)
  if cfg.output.exists():
    raise FileExistsError(cfg.output)
  torch.set_num_threads(cfg.cpu_threads)
  robot = Q1Robot(cfg.robot_xml).to("cpu")
  starts = RecoveryStarts.load(cfg.starts, robot, "cpu")
  candidates = load_candidates((cfg.candidate,), starts, robot)
  candidate = next((c for c in candidates if c.row == cfg.candidate_row), None)
  if candidate is None:
    raise ValueError(
      f"Candidate row {cfg.candidate_row} does not exist in {cfg.candidate}"
    )
  trials: list[ReferenceStep | None] = [None]
  reset_bank = starts
  if cfg.heldout is not None:
    reference = RecoveryStarts.load(cfg.heldout, robot, "cpu")
    if reference.joint_targets is None:
      raise ValueError("Held-out source states must include captured actuator targets")
    if cfg.start_mode == "reset":
      reset_bank = reference
    trials = list(heldout_steps(cfg.heldout, candidate, cfg.max_starts))
  elif not cfg.auto_handoff:
    raise ValueError("Supply --heldout to evaluate a window, or select --auto-handoff")

  payload = checkpoint_on(cfg.checkpoint, robot, "cpu")
  if payload.get("goal") != "micro_lift":
    raise ValueError("Expected a micro_lift recovery checkpoint")
  training_bank = cfg.heldout is not None and payload["starts_sha256"] == digest(
    cfg.heldout
  )
  if training_bank and not cfg.allow_training_bank:
    raise ValueError(
      "Use a held-out bank or pass --allow-training-bank for diagnostics"
    )
  phase_limit = int(payload["episode_steps"])
  goal_steps = int(payload["stand_steps"])
  if not 1 <= goal_steps <= phase_limit:
    raise ValueError("Invalid micro-lift dwell or phase limit in checkpoint")
  env = MicroLiftRecoveryEnv(
    robot,
    reset_bank,
    1,
    "cpu",
    episode_steps=len(candidate.actions) + phase_limit + 1500,
    stand_steps=goal_steps,
    min_height_m=float(payload["micro_lift_min_height_m"]),
    max_height_m=float(payload["micro_lift_max_height_m"]),
    balance_weight=float(payload["micro_lift_balance_weight"]),
  )
  fixed_action_std = payload.get("fixed_action_std")
  learner = ActorCritic(
    env.actor_obs_dim,
    env.critic_obs_dim,
    env.action_dim,
    payload["hidden"],
    fixed_action_std=fixed_action_std,
  )
  learner.load_state_dict(payload["model"])
  learner.eval()
  action_std = learner._action_log_std().exp() if cfg.sample_seed is not None else None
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
  for trial in trials:
    env.standing_goal = True
    reset_index = (
      trial.row
      if cfg.start_mode == "reset" and trial is not None
      else candidate.start_index
    )
    obs, _ = env.reset(ids, torch.tensor([reset_index]))
    qpos = [meter.live.qpos.copy()]
    contacts = [env._active_contacts()[0].numpy().copy()]
    demo = Demonstration(env, meter) if cfg.demo_output is not None else None
    limit = len(candidate.actions) if trial is None else trial.step
    if cfg.start_mode == "reset":
      limit = 0
    basin_dwell = 0
    triggered = False
    for action in candidate.actions[:limit]:
      if demo is not None:
        demo.record(0, obs, action[None])
      obs, _, _, _, _ = env.step(action[None])
      qpos.append(meter.live.qpos.copy())
      contacts.append(env.support_contacts[0].numpy().copy())
      if cfg.auto_handoff:
        sample = meter.read()
        basin_dwell = basin_dwell + 1 if sample.in_basin(cfg.capture_margin_m) else 0
        if basin_dwell == cfg.basin_steps:
          triggered = True
          break
    prefix_steps = len(qpos) - 1
    step = trial.step if trial is not None else prefix_steps
    if trial is not None:
      if cfg.start_mode == "replay" and not (
        np.allclose(qpos[-1], trial.qpos, rtol=0, atol=2e-6)
        and np.allclose(meter.live.qvel, trial.qvel, rtol=0, atol=2e-5)
      ):
        raise ValueError(
          f"Held-out state does not match CPU prefix replay at step {step}"
        )
      if not torch.allclose(current_target(env), trial.joint_target, rtol=0, atol=2e-6):
        raise ValueError(f"Held-out actuator target does not match prefix step {step}")
    source_support = support_metrics(meter)
    env.standing_goal = False
    env.stand_count.zero_()
    trailing = longest = 0
    in_band = supported_in_band = band_trailing = longest_in_band = 0
    longest_training_goal = 0
    failures: Counter[str] = Counter()
    peak_height = float(qpos[-1][2])
    supported_peak_height = peak_height
    first_contact_loss = None
    first_loss_side = None
    first_loss_nonfoot: tuple[str, ...] = ()
    first_loss_has_nonfoot = False
    generator = None
    if cfg.sample_seed is not None:
      # A given source step uses the same noise in reset and continuous replay.
      generator = torch.Generator().manual_seed((cfg.sample_seed + step) % (1 << 64))
    start_lift = not cfg.auto_handoff or triggered
    status = "phase_timeout" if start_lift else "no_support_handoff"
    micro_steps = 0
    for tick in range(1, (phase_limit if start_lift else 0) + 1):
      micro_steps = tick
      action = learner.deterministic(obs)
      if action_std is not None:
        action = action + action_std * torch.randn(action.shape, generator=generator)
      if demo is not None:
        demo.record(1, obs, action)
      obs, _, _, _, _ = env.step(action)
      sample = meter.read()
      floor = env.support_contacts[0].numpy().copy()
      qpos.append(meter.live.qpos.copy())
      contacts.append(floor)
      peak_height = max(peak_height, sample.height_m)
      missing = (~floor[:2]) | (np.asarray(sample.foot_load_bw) <= 0)
      nonfoot = bool(floor[2]) or bool(sample.other_contacts)
      supported = not missing.any() and not nonfoot
      in_height_band = env.min_height_m <= sample.height_m <= env.max_height_m
      training_goal = int(env.stand_count[0])
      longest_training_goal = max(longest_training_goal, training_goal)
      if in_height_band:
        in_band += 1
        supported_in_band += int(supported)
        failures.update(failed_subgates(env, sample, supported, cfg.capture_margin_m))
      band_trailing = band_trailing + 1 if in_height_band and supported else 0
      longest_in_band = max(longest_in_band, band_trailing)
      if not supported:
        first_contact_loss = tick
        if missing.all():
          first_loss_side = "both"
        elif missing.any():
          first_loss_side = "left" if missing[0] else "right"
        first_loss_nonfoot = sample.other_contacts
        first_loss_has_nonfoot = nonfoot
        status = "lost_bilateral_only_contact"
        break
      supported_peak_height = max(supported_peak_height, sample.height_m)
      meets_goal = (
        training_goal > 0
        and sample.loaded
        and sample.capture_margin_m is not None
        and sample.capture_margin_m >= cfg.capture_margin_m
      )
      trailing = trailing + 1 if meets_goal else 0
      longest = max(longest, trailing)
      if trailing >= goal_steps:
        status = "goal_passed"
        break
    micro_passed = status == "goal_passed"
    result = {
      "source_step": step,
      "source_seconds": step / 50,
      "start_mode": cfg.start_mode,
      "source_support": source_support,
      "micro_lift_passed": micro_passed,
      "micro_lift_status": status,
      "micro_lift_steps": micro_steps,
      "longest_micro_lift_steps": longest,
      "longest_training_goal_steps": longest_training_goal,
      "in_band_steps": in_band,
      "supported_in_band_steps": supported_in_band,
      "supported_in_band_seconds": supported_in_band / 50,
      "longest_supported_in_band_steps": longest_in_band,
      "failed_in_band_subgates": dict(failures),
      "peak_micro_lift_pelvis_height_m": peak_height,
      "peak_bilateral_pelvis_height_m": supported_peak_height if start_lift else None,
      "first_micro_lift_contact_loss_step": first_contact_loss,
      "first_micro_lift_contact_loss_side": first_loss_side,
      "first_micro_lift_loss_had_nonfoot_contact": first_loss_has_nonfoot,
      "first_micro_lift_loss_nonfoot_links": first_loss_nonfoot,
      "micro_lift_end_support": support_metrics(meter),
      "stand_attempted": False,
      "stand_passed": False,
    }
    if cfg.auto_handoff:
      result["handoff_step"] = step if triggered else None
      result["prefix_steps"] = prefix_steps
    if micro_passed and teacher is not None and deep_policy is not None:
      env.standing_goal = True
      env.stand_count.zero_()
      result["stand_attempted"] = True
      result.update(
        replay_bridge(
          env,
          meter,
          teacher,
          deep_policy,
          obs,
          qpos,
          contacts,
          partial(demo.record, 2) if demo is not None else None,
        )
      )
    if demo is not None and cfg.demo_output is not None and result["stand_passed"]:
      if len(demo.actions) != len(qpos) - 1:
        raise RuntimeError("Demonstration does not span the continuous rollout")
      demo.save(cfg.demo_output, candidate, cfg, result["consecutive_standing_steps"])
      result["demo_output"] = str(cfg.demo_output)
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
          prefix_steps=prefix_steps,
          source_step=step,
          start_mode=cfg.start_mode,
          micro_lift_end_step=prefix_steps + micro_steps,
          micro_lift_passed=micro_passed,
          stand_passed=result["stand_passed"],
          controller="cpu_continuous_micro_lift"
          if cfg.start_mode == "replay"
          else "cpu_reset_micro_lift",
        )
      result["trace"] = str(trace)
    results.append(result)

  all_failures: Counter[str] = Counter()
  for row in results:
    all_failures.update(row["failed_in_band_subgates"])
  contact_loss_by_side = Counter(
    row["first_micro_lift_contact_loss_side"] or "nonfoot"
    for row in results
    if row["first_micro_lift_contact_loss_step"] is not None
  )
  report = {
    "checkpoint": str(cfg.checkpoint),
    "source_candidate": str(cfg.candidate),
    "candidate_row": candidate.row,
    "original_start_index": candidate.start_index,
    "original_start_class": starts.labels[int(starts.class_ids[candidate.start_index])],
    "auto_handoff": cfg.auto_handoff,
    "required_basin_steps": cfg.basin_steps if cfg.auto_handoff else None,
    "heldout_bank": str(cfg.heldout) if cfg.heldout is not None else None,
    "holdout_kind": "single_source_online_handoff"
    if cfg.auto_handoff
    else "training_bank_diagnostic"
    if training_bank
    else "temporally_separated_steps_of_same_candidate",
    "start_mode": cfg.start_mode,
    "sample_seed": cfg.sample_seed,
    "fixed_action_std": fixed_action_std,
    "target_height_band_m": [env.min_height_m, env.max_height_m],
    "evaluated_starts": len(results),
    "micro_lift_dwell_steps": goal_steps,
    "required_capture_margin_m": cfg.capture_margin_m,
    "micro_lift_passed": sum(int(x["micro_lift_passed"]) for x in results),
    "longest_micro_lift_steps": max(x["longest_micro_lift_steps"] for x in results),
    "longest_training_goal_steps": max(
      x["longest_training_goal_steps"] for x in results
    ),
    "training_goal_episodes": sum(
      x["longest_training_goal_steps"] >= goal_steps for x in results
    ),
    "in_band_steps": sum(x["in_band_steps"] for x in results),
    "supported_in_band_steps": sum(x["supported_in_band_steps"] for x in results),
    "supported_in_band_seconds": sum(x["supported_in_band_steps"] for x in results)
    / 50,
    "longest_supported_in_band_steps": max(
      x["longest_supported_in_band_steps"] for x in results
    ),
    "failed_in_band_subgates": dict(all_failures),
    "contact_loss_by_side": dict(contact_loss_by_side),
    "best_supported_peak_pelvis_height_m": max(
      (
        x["peak_bilateral_pelvis_height_m"]
        for x in results
        if x["peak_bilateral_pelvis_height_m"] is not None
      ),
      default=None,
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
