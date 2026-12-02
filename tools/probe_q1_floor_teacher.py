"""Measure the basin of a Q1 floor demonstration by continuous native MuJoCo replay."""

import json
import multiprocessing
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from generate_q1_random_falls import (
  CARDINAL_ALIGNMENT,
  FallSampler,
)
from replay_q1_floor_demo import floor_measurement, reset_reference

from supermimic.recovery_bridge_eval import Candidate, SupportMeter
from supermimic.recovery_deep_distill import digest
from supermimic.recovery_deep_teacher import STAND_STEPS
from supermimic.recovery_fall_eval import strict_floor_standing
from supermimic.recovery_floor import FloorRecoveryEnv
from supermimic.recovery_floor_handoff import controllers
from supermimic.recovery_floor_tracking import (
  FloorReference,
  FloorTracker,
  FloorTrackingParams,
)
from supermimic.recovery_lift_feedback import (
  FEEDBACK_VARIANT,
  FeedbackParams,
  FeedbackReference,
  FeedbackTracker,
)
from supermimic.recovery_lift_tracking import (
  BASELINE,
  DEEP_ROUTE,
  VARIANTS,
  LiftReference,
  LiftTracker,
)
from supermimic.recovery_micro_eval import (
  Demonstration,
  current_target,
  failed_subgates,
)
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_token_actor import load_demonstration
from supermimic.robot import Q1Robot


def prepare_neighborhood(
  xml: Path, demo: Path, output: Path, *, neighbors: int = 8, seed: int = 41511
) -> dict:
  """Row zero is the exact reset; nearby rows have settled under unactuated gravity."""
  if neighbors < 0 or seed < 0:
    raise ValueError("Require a nonnegative seed and neighbor count")
  robot = Q1Robot(xml)
  sampler = FallSampler(robot)
  load_demonstration(demo, robot, "cpu")
  with np.load(demo, allow_pickle=False) as reference:
    q0, v0, t0 = (reference[k][0].copy() for k in ("qpos", "qvel", "joint_target_rad"))
  qpos, qvel, target = [q0], [v0], [t0]
  source = floor_measurement(sampler, q0, v0)
  if source["torso_forward_world_z"] < CARDINAL_ALIGNMENT:
    raise ValueError("The source demonstration must begin on the floor face up")
  rng = np.random.default_rng(seed)
  measures = [
    source | {"joint_rms_difference_rad": 0.0, "rotation_difference_rad": 0.0}
  ]
  proposals = 0
  while len(qpos) <= neighbors:
    proposals += 1
    if proposals > 100 * neighbors:
      raise RuntimeError(
        f"Could only settle {len(qpos) - 1} distinct neighboring starts"
      )
    proposal = q0.astype(np.float64).copy()
    proposal[7:] = np.clip(
      proposal[7:] + rng.normal(0, 0.035, 22), sampler.lower, sampler.upper
    )
    proposal[2] += 0.004
    fall = sampler.settle(proposal, "near_reference")
    if fall is None or fall.mode != "face_up":
      continue
    q, v = fall.qpos, fall.qvel
    rotation = 2 * np.arccos(
      np.clip(
        abs(q[3:7] @ q0[3:7]) / (np.linalg.norm(q[3:7]) * np.linalg.norm(q0[3:7])), 0, 1
      )
    )
    rms = np.sqrt(np.mean((q[7:] - q0[7:]) ** 2))
    if (
      rms > 0.20
      or rotation > 0.17
      or any(np.sqrt(np.mean((q[7:] - old[7:]) ** 2)) < 0.01 for old in qpos)
    ):
      continue
    measures.append(
      floor_measurement(sampler, q, v)
      | {
        "joint_rms_difference_rad": float(rms),
        "rotation_difference_rad": float(rotation),
      }
    )
    qpos.append(q)
    qvel.append(v)
    target.append(np.clip(q[7:] + t0 - q0[7:], sampler.lower, sampler.upper))
  with output.open("xb") as stream:
    np.savez_compressed(
      stream,
      qpos=np.stack(qpos),
      qvel=np.stack(qvel),
      joint_target_rad=np.stack(target),
      pose_class=np.full(len(qpos), "face_up"),
      start_kind=np.array(["exact_reference"] + ["perturbed_reference"] * neighbors),
      robot_joint_names=robot.joint_names,
      robot_name="q1_v3",
      root_quat_order="wxyz",
      asset_sha256=robot.asset_sha256,
      demonstration_sha256=digest(demo),
      seed=seed,
    )
  return {
    "states": len(qpos),
    "seed": seed,
    "proposals": proposals,
    "measurements": measures,
  }


@dataclass(frozen=True)
class ProbeConfig:
  robot_xml: Path
  starts: Path
  demo: Path
  micro_checkpoint: Path
  deep_starts: Path
  deep_checkpoint: Path
  trace_dir: Path
  basin_steps: int = 10
  capture_margin_m: float = 0.005
  auto_handoff: bool = True

  @property
  def checkpoint(self) -> Path:
    """Demonstration.save records the micro-lift checkpoint under this field."""
    return self.micro_checkpoint


@dataclass(frozen=True)
class Prefix:
  source: Path
  row: int
  arm: str
  actions: np.ndarray
  expected_ready: int | None = None


def read_prefixes(path, bank_hash, robot_hash, demo_hash, count):
  with np.load(path, allow_pickle=False) as archive:
    if archive["starts_sha256"].item() != bank_hash:
      raise ValueError(f"Search actions refer to a different start bank: {path}")
    if archive["demo_sha256"].item() != demo_hash or archive["fps"].item() != 50:
      raise ValueError(f"Search prefix reference or frequency differs: {path}")
    if archive["asset_sha256"].item() != robot_hash:
      raise ValueError(f"Search actions refer to a different robot: {path}")
    actions, indices, nominal = (
      archive[k] for k in ("actions", "start_indices", "is_nominal")
    )
    ready = archive["longest_ready_steps"]
    tracked = "floor_params_json" in archive
    if (
      ready.shape != indices.shape
      or ready.dtype.kind not in "iu"
      or np.any(ready < 0)
      or (actions.ndim == 3 and np.any(ready > actions.shape[1]))
      or actions.ndim != 3
      or actions.shape[-1] != 22
      or actions.shape[1] < 1
      or indices.shape != (len(actions),)
      or nominal.shape != indices.shape
      or nominal.dtype.kind != "b"
      or indices.dtype.kind not in "iu"
      or np.any(indices < 0)
      or np.any(indices >= count)
      or not np.isfinite(actions).all()
    ):
      raise ValueError(f"Invalid actions, start indices or nominal labels: {path}")
    return [
      (
        int(i),
        Prefix(
          path,
          row,
          "floor_tracking"
          if tracked
          else ("target_tracking" if nominal[row] else "search"),
          actions[row].astype(np.float32),
          int(ready[row]),
        ),
      )
      for row, i in enumerate(indices)
    ]


def lift_frame_quality(env, sample, bilateral, margin_m, feet_geometry):
  """Dense surrogate for ranking only. A frame with lost foot support earns zero."""
  if not bilateral or not sample.loaded or sample.capture_margin_m is None:
    return 0.0
  forward, lateral, width, _ = (float(x.item()) for x in feet_geometry)
  width_limit = min(0.045, 0.4 * width)
  low, high = env.min_height_m, env.max_height_m
  # Each term is zero within its own strict gate. Height has no standalone
  # reward: an overshoot is penalized just as an undershoot is.
  deficits = np.maximum(
    0.0,
    (
      max(low - sample.height_m, sample.height_m - high) / (0.5 * (high - low)),
      (0.88 - sample.torso_up_cos) / (1.0 - 0.88),
      sample.root_speed_m_s / 0.14 - 1,
      sample.root_spin_rad_s / 0.35 - 1,
      sample.joint_speed_rad_s / 0.80 - 1,
      abs(forward) / 0.065 - 1,
      (abs(lateral) - width_limit) / 0.045,
      (0.06 - width) / 0.06,
      (margin_m - sample.capture_margin_m) / max(0.005, margin_m),
      (0.10 - float(env.foot_load_bw[0].min())) / 0.10,
      (0.65 - float(env.foot_load_bw[0].sum())) / 0.65,
    ),
  )
  if not np.isfinite(deficits).all():
    return 0.0
  # The worst subgate dominates; other subgates break ties between frames
  # with similar bottlenecks. Removing all deficits gives one.
  return float(1.0 / (1.0 + deficits.max() + deficits.mean()))


class FloorWindow:
  """Rank simultaneous support measurements while keeping the real dwell gate authoritative."""

  def __init__(self, dwell, margin_m):
    self.frames = deque(maxlen=dwell)
    self.dwell = dwell
    self.margin_m = margin_m
    self.best = 0.0
    self.end_step = self.end_state = None
    self.failed = {}

  def observe(self, step, flags, sample):
    missing_foot = not bool(flags[:2].all())
    nonfoot = bool(flags[2] or sample.other_contacts)
    checks = sample.basin_failures(self.margin_m) | {
      "missing_foot_constraint": missing_foot,
      "nonfoot_contact": nonfoot,
      "insufficient_foot_load": not sample.loaded,
    }
    failed = [key for key, value in checks.items() if value]
    if not failed:
      quality = 1.0
    else:
      # Grade actual distances simultaneously, including both measured foot loads.
      # A missing hull has finite cost; an actual capture point outside the feet
      # is penalized according to its distance, in units of a centimeter.
      loads = sample.foot_load_bw
      margin = sample.capture_margin_m
      deficits = np.maximum(
        0.0,
        (
          float(missing_foot),
          float(nonfoot),
          (0.08 - min(loads)) / 0.08,
          (0.60 - sum(loads)) / 0.60,
          1.0 if margin is None else (self.margin_m - margin) / 0.01,
          max(0.15 - sample.height_m, sample.height_m - 0.37) / 0.11,
          (0.60 - sample.torso_up_cos) / 0.40,
          sample.root_speed_m_s / 0.18 - 1,
          sample.root_spin_rad_s / 0.40 - 1,
          sample.joint_speed_rad_s / 0.80 - 1,
        ),
      )
      quality = (
        float(1 / (1 + deficits.max() + deficits.mean()))
        if np.isfinite(deficits).all()
        else 0.0
      )
    self.frames.append((quality, failed))
    mean = sum(x for x, _ in self.frames) / self.dwell
    if mean > self.best or self.end_step is None:
      self.best, self.end_step = mean, step
      self.end_state = (
        (asdict(sample) | {"contact_flags": flags.tolist()}) if quality > 0.0 else None
      )
      self.failed = dict(Counter(k for _, misses in self.frames for k in misses))

  def report(self):
    return {
      "best_floor_window_quality": self.best,
      "best_floor_window_end_step": self.end_step,
      "best_floor_window_end_state": self.end_state,
      "best_floor_window_failed_checks": self.failed,
      "floor_window_steps": self.dwell,
    }


@torch.inference_mode()
def verify_start(
  cfg: ProbeConfig,
  index: int,
  kind: str,
  prefixes: list[Prefix],
  *,
  micro_variant: str | None = None,
  save_pose_trace: bool = False,
  feedback_params: FeedbackParams | None = None,
  lightweight: bool = False,
  score_lift: bool = False,
  floor_params: FloorTrackingParams | None = None,
  floor_demo: Path | None = None,
  score_floor: bool = False,
  floor_seed_path: Path | None = None,
) -> list[dict]:
  if floor_seed_path is not None and (floor_params is None or len(prefixes) != 1):
    raise ValueError("A floor search seed requires one closed-loop prefix")
  torch.set_num_threads(1)
  robot = Q1Robot(cfg.robot_xml)
  starts = RecoveryStarts.load(cfg.starts, robot, "cpu")
  env = FloorRecoveryEnv(robot, starts, 1, "cpu", 1800, STAND_STEPS)
  meter = SupportMeter(env)
  factory = controllers(cfg, env, None, meter)
  if lightweight and save_pose_trace:
    raise ValueError("Lightweight replay does not write pose traces")
  if (micro_variant == FEEDBACK_VARIANT) != (feedback_params is not None) or (
    feedback_params is not None and not isinstance(feedback_params, FeedbackParams)
  ):
    raise ValueError("Feedback parameters must accompany the feedback controller")
  if micro_variant is not None and micro_variant not in (*VARIANTS, FEEDBACK_VARIANT):
    raise ValueError(f"Unknown micro controller: {micro_variant}")
  reference = (
    LiftReference.load(cfg.demo, robot)
    if micro_variant not in (None, BASELINE, DEEP_ROUTE, FEEDBACK_VARIANT)
    else None
  )
  feedback_reference = (
    FeedbackReference.load(cfg.demo, robot) if feedback_params is not None else None
  )
  if floor_params is not None and not isinstance(floor_params, FloorTrackingParams):
    raise ValueError("Expected typed floor tracking parameters")
  floor_path = floor_demo or cfg.demo
  floor_ref = (
    FloorReference.load(floor_path, robot) if floor_params is not None else None
  )
  floor_hash = digest(floor_path) if floor_params is not None else None
  rows = []
  sampler = FallSampler(robot)
  if index == 0:
    with np.load(cfg.demo, allow_pickle=False) as ref:
      mode = str(ref["handoff_mode"].item())
  for trial, prefix in enumerate(prefixes):
    if index == 0:
      obs, _ = reset_reference(env, meter, cfg.starts, cfg.demo)
    else:
      obs, _ = env.reset(torch.tensor([0]), torch.tensor([index]))
    start_measurement = floor_measurement(sampler, meter.live.qpos, meter.live.qvel)
    floor_tracker = (
      FloorTracker(floor_params, floor_ref) if floor_params is not None else None
    )
    floor_window = (
      FloorWindow(cfg.basin_steps, cfg.capture_margin_m) if score_floor else None
    )
    attempt = factory()
    recording = None if lightweight else Demonstration(env, meter)
    feedback = (
      FeedbackTracker(feedback_params, feedback_reference)
      if feedback_reference is not None
      else None
    )
    previous_support = None
    quality_window = deque(maxlen=attempt.micro_dwell)
    best_quality = 0.0
    first_loss_side = None
    tracker = (
      LiftTracker(micro_variant, reference, deep_controller=attempt)
      if micro_variant not in (None, BASELINE, FEEDBACK_VARIANT)
      else None
    )
    poses = [meter.live.qpos.copy()] if save_pose_trace else []
    handoff_setpoint = None
    last_micro = first_contact_loss = first_in_band_failure = peak_supported_micro = (
      None
    )
    run = longest = 0
    steps = 0
    seed_targets, seed_actions = [], []
    actions = torch.from_numpy(prefix.actions)
    for step in range(1, env.episode_steps + 1):
      if attempt.phase == "floor":
        if attempt.steps["floor"] == len(actions):
          attempt.stop_reason = (
            "source_window_prefix_ended_before_live_gate"
            if floor_tracker is None
            and index == 0
            and prefix.arm == "raw_demo"
            and mode == "source_window"
            else "prefix_exhausted_before_handoff"
          )
          break
        action = (
          actions[attempt.steps["floor"]][None]
          if floor_tracker is None
          else floor_tracker.action(env, meter)
        )
        phase = 0
      elif attempt.phase == "micro" and feedback is not None:
        action, phase = feedback.action(env, meter, previous_support), 1
      elif attempt.phase == "micro" and tracker is not None:
        action, phase = tracker.action(env, obs, attempt.micro), 1
      else:
        action, phase = attempt.action(obs)
      if not torch.isfinite(action).all():
        attempt.stop_reason = "simulation_or_policy_error"
        break
      if recording is not None:
        recording.record(phase, obs, action)
      previous = meter.live.time
      try:
        obs, _, _, _, _ = env.step(action)
      except FloatingPointError:
        attempt.stop_reason = "simulation_or_policy_error"
        break
      if (
        abs(meter.live.time - previous - 0.02) > 1e-7 or meter.live.warning.number.any()
      ):
        attempt.stop_reason = "simulation_or_policy_error"
        break
      steps = step
      if phase == 0 and floor_seed_path is not None:
        seed_targets.append(current_target(env).numpy().copy())
        seed_actions.append(action[0].numpy().copy())
      sample = meter.read()
      previous_support = sample
      flags = env.support_contacts[0].numpy()
      standing = strict_floor_standing(env, meter, sample)
      run = run + 1 if standing else 0
      longest = max(longest, run)
      attempt.observe(step, flags, sample)
      if phase == 0 and floor_window is not None:
        floor_window.observe(step, flags, sample)
      if save_pose_trace:
        poses.append(meter.live.qpos.copy())
        if attempt.support_handoff == step:
          handoff_setpoint = current_target(env).numpy().copy()
      if phase == 1 and (micro_variant is not None or score_lift):
        contact = bool(flags[:2].all() and not flags[2] and not sample.other_contacts)
        if contact and sample.loaded:
          peak_supported_micro = max(sample.height_m, peak_supported_micro or 0.0)
        geometry = env._balance_metrics(env.simulator.state()) if score_lift else None
        misses = failed_subgates(
          env, sample, contact, cfg.capture_margin_m, geometry=geometry
        )
        if score_lift:
          quality_window.append(
            lift_frame_quality(env, sample, contact, cfg.capture_margin_m, geometry)
          )
          # A four-frame peak may contribute at most 4/dwell. Count only
          # physically adjacent micro steps from this continuous rollout.
          best_quality = max(best_quality, sum(quality_window) / attempt.micro_dwell)
        misses["height_band"] = (
          not env.min_height_m <= sample.height_m <= env.max_height_m
        )
        last_micro = {
          "step": step,
          "micro_step": attempt.steps["micro"],
          **asdict(sample),
          "contact_flags": flags.tolist(),
          "failed_lift_checks": [k for k, fail in misses.items() if fail],
          "consecutive_ready_steps": 0
          if attempt.stop_reason == "micro_lift_lost_bilateral_only_contact"
          else attempt.lift_run,
        }
        if attempt.stop_reason == "micro_lift_lost_bilateral_only_contact":
          first_contact_loss = last_micro
          lost = [
            side
            for i, side in enumerate(("left", "right"))
            if not flags[i] or sample.foot_load_bw[i] <= 0.0
          ]
          first_loss_side = (
            "both" if len(lost) == 2 else next(iter(lost), "nonfoot_only")
          )
        if (
          not misses["height_band"]
          and any(misses.values())
          and first_in_band_failure is None
        ):
          first_in_band_failure = last_micro
      if run == STAND_STEPS or attempt.stop_reason:
        break
    passed = (
      run == STAND_STEPS
      and attempt.phase == "stand"
      and attempt.lift_handoff is not None
    )
    row = {
      "start_index": index,
      "start_kind": kind,
      "arm": prefix.arm,
      "prefix_length": len(actions),
      "candidate_file": str(prefix.source),
      "candidate_row": prefix.row,
      "search_reported_ready_steps": prefix.expected_ready,
      "stand_passed": passed,
      "evaluated_steps": steps,
      "longest_strict_stand_steps": longest,
      "failure": None if passed else attempt.stop_reason or attempt.horizon_reason(),
      **attempt.report(),
    }
    if floor_seed_path is not None:
      if not seed_actions or row["failure"] == "simulation_or_policy_error":
        raise ValueError(f"Invalid native floor seed at start {index}")
      # Preserve the common control budget when this floor phase finished early.
      remaining = len(prefix.actions) - len(seed_actions)
      with floor_seed_path.open("xb") as stream:
        np.savez_compressed(
          stream,
          targets=np.pad(np.stack(seed_targets), ((0, remaining), (0, 0)), mode="edge"),
          actions=np.pad(np.stack(seed_actions), ((0, remaining), (0, 0))),
          executed_steps=len(seed_actions),
          start_index=index,
          starts_sha256=digest(cfg.starts),
          demo_sha256=digest(cfg.demo),
          floor_reference_sha256=floor_hash,
          asset_sha256=robot.asset_sha256,
          fps=50,
        )
    stem = f"start_{index:03d}_trial_{trial:03d}"
    if floor_window is not None:
      row.update(floor_window.report(), floor_start_measurement=start_measurement)
    if floor_tracker is not None:
      stem += "_floor_tracking"
      row.update(
        arm="floor_tracking",
        floor_params=asdict(floor_params),
        floor_reference_sha256=floor_hash,
        floor_action_budget=len(actions),
        prefix_length=attempt.steps["floor"],
        candidate_file=None,
        candidate_row=None,
        search_reported_ready_steps=None,
      )
    if micro_variant is not None:
      stem += f"_{micro_variant}"
      row.update(
        micro_variant=micro_variant,
        peak_supported_micro_height_m=peak_supported_micro,
        last_micro_measurement=last_micro,
        first_micro_contact_loss=first_contact_loss,
        first_in_band_failure=first_in_band_failure,
      )
    if score_lift:
      row.update(
        best_lift_window_quality=best_quality,
        lift_window_steps=attempt.micro_dwell,
        first_micro_contact_loss_side=first_loss_side,
      )
    if feedback_params is not None:
      row["feedback_params"] = asdict(feedback_params)
    if save_pose_trace:
      cfg.trace_dir.mkdir(parents=True, exist_ok=True)
      pose_path = cfg.trace_dir / f"{stem}_poses.npz"
      with pose_path.open("xb") as stream:
        np.savez_compressed(
          stream,
          qpos=np.asarray(poses),
          **(
            {"handoff_setpoint_rad": handoff_setpoint}
            if handoff_setpoint is not None
            else {}
          ),
          phase_ids=np.asarray(recording.phases[:steps], dtype=np.int8),
          fps=50,
          start_index=index,
          micro_variant=micro_variant or BASELINE,
          robot_joint_names=robot.joint_names,
          root_quat_order="wxyz",
          asset_sha256=robot.asset_sha256,
        )
      row["pose_trace"] = str(pose_path)
    if passed and recording is not None:
      cfg.trace_dir.mkdir(parents=True, exist_ok=True)
      path = cfg.trace_dir / f"{stem}.npz"
      source, row_id = prefix.source, prefix.row
      if floor_tracker is not None:
        # The input Prefix only supplied the time budget. Archive the commands
        # actually issued under feedback for independent playback.
        source, row_id = cfg.trace_dir / f"{stem}_prefix.npz", 0
        executed = np.stack(recording.actions[: attempt.steps["floor"]])
        with source.open("xb") as stream:
          np.savez_compressed(
            stream,
            actions=executed[None],
            start_indices=[index],
            is_nominal=[False],
            longest_ready_steps=[attempt.longest_basin],
            floor_params_json=json.dumps(
              asdict(floor_params), sort_keys=True, allow_nan=False
            ),
            floor_reference_sha256=floor_hash,
            fps=50,
            asset_sha256=robot.asset_sha256,
            demo_sha256=digest(cfg.demo),
            starts_sha256=digest(cfg.starts),
          )
        actions = torch.from_numpy(executed)
        row.update(candidate_file=str(source), candidate_row=row_id)
      elif prefix.arm == "raw_demo":
        # Export the actual transferred command stream (including any settling
        # tail), so source_candidate in the new demo is directly replayable.
        raw_name = (
          f"{stem}_raw_prefix.npz"
          if micro_variant
          else f"start_{index:03d}_raw_prefix.npz"
        )
        source, row_id = cfg.trace_dir / raw_name, 0
        with source.open("xb") as stream:
          np.savez_compressed(
            stream,
            actions=prefix.actions[None],
            start_indices=np.array([index]),
            fps=50,
            asset_sha256=robot.asset_sha256,
            demo_sha256=digest(cfg.demo),
            starts_sha256=digest(cfg.starts),
          )
      candidate = Candidate(source, row_id, index, None, actions, None)
      recording.save(
        path,
        candidate,
        cfg,
        run,
        micro_variant=micro_variant,
        micro_reference_sha256=digest(cfg.deep_starts)
        if micro_variant == DEEP_ROUTE
        else (
          digest(cfg.demo)
          if reference is not None or feedback_params is not None
          else None
        ),
        floor_params=asdict(floor_params) if floor_params is not None else None,
        floor_reference_sha256=floor_hash,
        feedback_params=asdict(feedback_params)
        if feedback_params is not None
        else None,
      )
      row["trace"] = str(path)
    rows.append(row)
  return rows


def verify_prefixes(
  xml: Path,
  starts: Path,
  demo: Path,
  micro_checkpoint: Path,
  deep_starts: Path,
  deep_checkpoint: Path,
  output: Path,
  *,
  candidates: tuple[Path, ...] = (),
  workers: int = 1,
  only_indices: tuple[int, ...] | None = None,
) -> dict:
  """Raw demonstration, target tracking, and selected searches share native CPU physics and gates."""
  if output.exists():
    raise FileExistsError(output)
  robot = Q1Robot(xml)
  bank = RecoveryStarts.load(starts, robot, "cpu")
  verified = load_demonstration(demo, robot, "cpu")
  with (
    np.load(demo, allow_pickle=False) as ref,
    np.load(starts, allow_pickle=False) as initial,
  ):
    if any(
      not np.array_equal(ref[k][0], initial[k][0])
      for k in ("qpos", "qvel", "joint_target_rad")
    ):
      raise ValueError(
        "Row zero must be the exact demonstration frame zero and command"
      )
    if (
      digest(micro_checkpoint) != ref["micro_checkpoint_sha256"].item()
      or digest(deep_checkpoint) != ref["deep_checkpoint_sha256"].item()
    ):
      raise ValueError("The downstream teachers differ from the demonstration")
    handoff_mode = str(ref["handoff_mode"].item())
    kinds = initial["start_kind"].tolist()
    if len(kinds) != len(bank.states) or kinds[0] != "exact_reference":
      raise ValueError("Expected a start kind per row, beginning with exact_reference")
  indices = list(range(len(kinds))) if only_indices is None else list(only_indices)
  if (
    workers < 1
    or not indices
    or len(indices) != len(set(indices))
    or any(i < 0 or i >= len(kinds) for i in indices)
  ):
    raise ValueError("Require positive workers and distinct in-range starts")
  bank_hash = digest(starts)
  raw = Prefix(demo, 0, "raw_demo", verified.actions[verified.phase_rows[0]].numpy())
  trials = {i: [] for i in indices}
  for path in candidates:
    for i, seq in read_prefixes(
      path, bank_hash, robot.asset_sha256, verified.sha256, len(kinds)
    ):
      if i in trials:
        trials[i].append(seq)
  for i, proposals in trials.items():
    # Use the same time budget for all arms. After raw replay runs out,
    # zero latent motion holds its last applied target through the settling tail.
    if proposals:
      horizons = {len(p.actions) for p in proposals}
      if len(horizons) != 1 or min(horizons) < len(raw.actions):
        raise ValueError(
          f"Search and nominal actions need a common horizon for row {i}"
        )
      hold = np.zeros(
        (horizons.pop() - len(raw.actions), robot.model.nu), dtype=np.float32
      )
      proposals.insert(
        0, Prefix(demo, 0, "raw_demo", np.concatenate((raw.actions, hold)))
      )
    else:
      proposals.append(raw)
  traces = output.with_name(output.stem + "-traces")
  traces.mkdir(parents=True, exist_ok=False)
  cfg = ProbeConfig(
    xml, starts, demo, micro_checkpoint, deep_starts, deep_checkpoint, traces
  )
  if workers == 1:
    groups = [verify_start(cfg, i, kinds[i], trials[i]) for i in indices]
  else:
    with ProcessPoolExecutor(
      min(workers, len(indices)), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
      jobs = [pool.submit(verify_start, cfg, i, kinds[i], trials[i]) for i in indices]
      groups = [job.result() for job in jobs]
  rows = [row for group in groups for row in group]
  report = {
    "starts_sha256": bank_hash,
    "source_handoff_mode": handoff_mode,
    "source_prefix_length": len(raw.actions),
    "demonstration_sha256": verified.sha256,
    "micro_checkpoint_sha256": digest(micro_checkpoint),
    "deep_checkpoint_sha256": digest(deep_checkpoint),
    "deep_starts_sha256": digest(deep_starts),
    "candidate_files": {str(p): digest(p) for p in candidates},
    "support_handoff_dwell_steps": cfg.basin_steps,
    "required_capture_margin_m": cfg.capture_margin_m,
    "required_stand_steps": STAND_STEPS,
    "episode_horizon": 1800,
    "exact_reference": next(
      (r for r in rows if r["start_index"] == 0 and r["arm"] == "raw_demo"), None
    ),
    "rows": rows,
  }
  with output.open("x") as stream:
    json.dump(report, stream, allow_nan=False, indent=2)
    stream.write("\n")
  return report
