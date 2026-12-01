"""Test whether a learned floor controller can hand unseen falls to the lift/stand teachers."""

import math
from collections import Counter
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import tyro

from supermimic import recovery_fall_eval
from supermimic.recovery_bridge_eval import Support, SupportMeter, deep_bridge_anchor
from supermimic.recovery_crouch import supported_crouch
from supermimic.recovery_deep_distill import digest, load_deep_support_policy
from supermimic.recovery_deep_teacher import DeepSupportTeacher, deep_support_command
from supermimic.recovery_floor import FloorRecoveryEnv
from supermimic.recovery_micro_eval import current_target, failed_subgates
from supermimic.recovery_micro_lift import supported_micro_lift
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_train import checkpoint_on, policy_from_checkpoint


@dataclass(kw_only=True)
class Config(recovery_fall_eval.Config):
  micro_checkpoint: Path
  deep_starts: Path
  deep_checkpoint: Path
  basin_steps: int = 10
  capture_margin_m: float = 0.005


class Attempt:
  """Only the action provider changes. The floor evaluator owns the world and success counter."""

  def __init__(
    self, cfg, env, floor, meter, micro, micro_dwell, micro_limit, teacher, deep
  ):
    self.cfg = cfg
    self.env = env
    self.floor = floor
    self.micro = micro
    self.meter = meter
    self.micro_dwell = micro_dwell
    self.micro_limit = micro_limit
    self.teacher = teacher
    self.deep = deep
    self.phase = "floor"
    self.steps: Counter = Counter()
    self.stop_reason = None
    self.basin_run = self.longest_basin = 0
    self.lift_run = self.longest_lift = 0
    self.support_handoff = self.lift_handoff = None
    self.loaded_prefix = 0
    self.missing_hull = self.defined_margin = self.positive_margin = (
      self.margin_passed
    ) = 0
    self.max_margin_m = None
    self.contact_failures: Counter = Counter()
    self.gate_failures: Counter = Counter()
    self.lift_in_band = 0
    self.lift_failures: Counter = Counter()
    self.best_rank = None
    self.best_supported_state = None
    self.handoff_support = None
    self.anchor = None
    self.shallow_step = 0

  def action(self, obs):
    if self.phase == "floor":
      return self.floor.deterministic(obs), int(self.floor.token_ids(obs).item())
    if self.phase == "micro":
      return self.micro.deterministic(obs), 1
    command = deep_support_command(self.teacher, self.anchor, self.steps["stand"])
    return self.deep(obs, command, current_target(self.env)[None]), 2

  def observe(self, step: int, flags: np.ndarray, measured: Support | None):
    self.steps[self.phase] += 1
    sample = measured if measured is not None else self.meter.read()
    if self.phase == "floor":
      self.check_floor(step, flags, sample)
    elif self.phase == "micro":
      self.check_lift(step, flags, sample)
    else:
      if not flags[:2].all() or flags[2]:
        self.stop_reason = "stand_lost_bilateral_only_contact"
      elif self.steps["stand"] == self.shallow_step and not bool(
        supported_crouch(self.env, self.env.simulator.state())[0]
      ):
        self.stop_reason = "stand_missed_shallow_guard"
      elif self.steps["stand"] == self.shallow_step + 265:
        self.stop_reason = "stand_teacher_did_not_hold_stand"

  def check_floor(self, step: int, flags: np.ndarray, sample: Support):
    bilateral = bool(flags[:2].all() and not flags[2])
    self.contact_failures.update(
      k
      for k, failed in {
        "missing_foot_constraint": not flags[:2].all(),
        "nonfoot_contact": bool(flags[2] or sample.other_contacts),
        "insufficient_foot_load": not sample.loaded,
      }.items()
      if failed
    )
    loaded = bilateral and sample.loaded and not sample.other_contacts
    if loaded:
      self.loaded_prefix += 1
      failed = sample.basin_failures(self.cfg.capture_margin_m)
      self.gate_failures.update(k for k, miss in failed.items() if miss)
      self.basin_run = self.basin_run + 1 if not any(failed.values()) else 0
      self.longest_basin = max(self.longest_basin, self.basin_run)
      margin = sample.capture_margin_m
      if margin is None:
        self.missing_hull += 1
      elif math.isfinite(margin):
        self.defined_margin += 1
        self.positive_margin += int(margin > 0)
        self.margin_passed += int(margin >= self.cfg.capture_margin_m)
        self.max_margin_m = (
          margin if self.max_margin_m is None else max(self.max_margin_m, margin)
        )
      else:
        self.stop_reason = "simulation_or_policy_error"
        return
      rank = (
        -sum(failed.values()),
        self.basin_run,
        -math.inf if margin is None else margin,
      )
      if self.best_rank is None or rank > self.best_rank:
        self.best_rank = rank
        self.best_supported_state = {"step": step, **asdict(sample)}
    else:
      self.basin_run = 0
    if self.basin_run >= self.cfg.basin_steps:
      self.support_handoff = step
      self.handoff_support = asdict(sample)
      self.phase = "micro"

  def check_lift(self, step: int, flags: np.ndarray, sample: Support):
    if (
      not flags[:2].all()
      or flags[2]
      or min(sample.foot_load_bw) <= 0
      or sample.other_contacts
    ):
      self.stop_reason = "micro_lift_lost_bilateral_only_contact"
      return
    if self.env.min_height_m <= sample.height_m <= self.env.max_height_m:
      self.lift_in_band += 1
      misses = failed_subgates(self.env, sample, True, self.cfg.capture_margin_m)
      self.lift_failures.update(k for k, miss in misses.items() if miss)
    ready = (
      sample.loaded
      and sample.capture_margin_m is not None
      and sample.capture_margin_m >= self.cfg.capture_margin_m
      and bool(supported_micro_lift(self.env, self.env.simulator.state())[0])
    )
    self.lift_run = self.lift_run + 1 if ready else 0
    self.longest_lift = max(self.longest_lift, self.lift_run)
    if self.lift_run >= self.micro_dwell:
      self.lift_handoff = step
      self.phase = "stand"
      self.anchor, self.shallow_step = deep_bridge_anchor(self.env, self.teacher)
    elif self.steps["micro"] >= self.micro_limit:
      self.stop_reason = "micro_lift_teacher_timeout"

  def horizon_reason(self) -> str:
    return {
      "floor": "never_reached_support_handoff",
      "micro": "full_horizon_elapsed_during_lift",
      "stand": "full_horizon_elapsed_during_stand",
    }[self.phase]

  def report(self) -> dict:
    return {
      "controller_phase_steps": dict(self.steps),
      "first_support_handoff_step": self.support_handoff,
      "first_micro_lift_step": self.lift_handoff,
      "longest_basin_steps": self.longest_basin,
      "loaded_bilateral_prefix_steps": self.loaded_prefix,
      "loaded_missing_hull_steps": self.missing_hull,
      "loaded_defined_margin_steps": self.defined_margin,
      "loaded_positive_margin_steps": self.positive_margin,
      "loaded_margin_pass_steps": self.margin_passed,
      "max_loaded_capture_margin_m": self.max_margin_m,
      "prefix_contact_failure_steps": dict(self.contact_failures),
      "gate_failure_steps": dict(self.gate_failures),
      "best_loaded_prefix_state": self.best_supported_state,
      "handoff_support": self.handoff_support,
      "longest_micro_lift_steps": self.longest_lift,
      "micro_lift_supported_in_band_steps": self.lift_in_band,
      "micro_lift_in_band_failure_steps": dict(self.lift_failures),
    }


def controllers(cfg: Config, env: FloorRecoveryEnv, floor, meter: SupportMeter):
  robot = env.robot
  payload = checkpoint_on(cfg.micro_checkpoint, robot, "cpu")
  if payload.get("goal") != "micro_lift":
    raise ValueError("Expected a trained micro_lift checkpoint")
  dwell, limit = int(payload["stand_steps"]), int(payload["episode_steps"])
  low, high = payload["micro_lift_min_height_m"], payload["micro_lift_max_height_m"]
  if not (1 <= dwell <= limit and 0 < low < high < env.nominal_height):
    raise ValueError("Invalid micro-lift height or duration in checkpoint")
  env.min_height_m, env.max_height_m = low, high
  micro = policy_from_checkpoint(payload, env, "cpu")
  deep_bank = RecoveryStarts.load(cfg.deep_starts, robot, "cpu")
  teacher = DeepSupportTeacher.load(cfg.deep_starts, deep_bank, "cpu")
  deep_payload = torch.load(cfg.deep_checkpoint, weights_only=True, map_location="cpu")
  if deep_payload["reference_bank_sha256"] != digest(cfg.deep_starts):
    raise ValueError("The standing controller was fitted against a different bank")
  deep = load_deep_support_policy(env, cfg.deep_checkpoint)
  return partial(Attempt, cfg, env, floor, meter, micro, dwell, limit, teacher, deep)


def evaluate_rows(cfg: Config, indices: list[int], examples: set[int]) -> list[dict]:
  return recovery_fall_eval.evaluate_rows(cfg, indices, examples, controllers)


def prefix_metrics(rows: list[dict]) -> dict:
  """Aggregate exact CPU measurements; the support-frame counts can overlap."""
  margins = [
    row["max_loaded_capture_margin_m"]
    for row in rows
    if row["max_loaded_capture_margin_m"] is not None
  ]
  failed_checks = Counter()
  for row in rows:
    failed_checks.update(row["gate_failure_steps"])
  return {
    "starts": len(rows),
    "supported": sum(row["first_bilateral_support_step"] is not None for row in rows),
    "handoff_triggered": sum(
      row["first_support_handoff_step"] is not None for row in rows
    ),
    "teacher_lift_completed": sum(
      row["first_micro_lift_step"] is not None for row in rows
    ),
    "stood": sum(row["stand_passed"] for row in rows),
    "numeric_failures": sum(
      row["failure"] == "simulation_or_policy_error" for row in rows
    ),
    "longest_ready_streak_steps": max(row["longest_basin_steps"] for row in rows),
    "starts_with_defined_margin": sum(
      row["loaded_defined_margin_steps"] > 0 for row in rows
    ),
    "starts_with_passing_margin": sum(
      row["loaded_margin_pass_steps"] > 0 for row in rows
    ),
    "starts_with_ready_tick": sum(row["longest_basin_steps"] > 0 for row in rows),
    "loaded_prefix_steps": sum(row["loaded_bilateral_prefix_steps"] for row in rows),
    "loaded_missing_hull_steps": sum(row["loaded_missing_hull_steps"] for row in rows),
    "loaded_defined_margin_steps": sum(
      row["loaded_defined_margin_steps"] for row in rows
    ),
    "loaded_positive_margin_steps": sum(
      row["loaded_positive_margin_steps"] for row in rows
    ),
    "loaded_margin_pass_steps": sum(row["loaded_margin_pass_steps"] for row in rows),
    "max_loaded_capture_margin_m": max(margins, default=None),
    "failures_on_loaded_steps": dict(failed_checks),
  }


def compare_prefixes(baseline: dict, candidate: dict) -> dict:
  """Compare a frozen floor policy and its support specialist on identical falls."""
  if (
    baseline["prefix_goal"] != "floor_recovery"
    or candidate["prefix_goal"] != "support_handoff"
    or candidate["source_checkpoint_sha256"] != baseline["checkpoint_sha256"]
    or candidate["source_train_sha256"] != baseline["training_sha256"]
    or candidate["source_update"] != baseline["update"]
  ):
    raise ValueError("Expected the specialist and its own original floor checkpoint")
  fixed = (
    "episode_steps",
    "heldout_sha256",
    "robot_asset_sha256",
    "micro_checkpoint_sha256",
    "deep_starts_sha256",
    "deep_checkpoint_sha256",
    "required_stand_steps",
    "support_handoff_dwell_steps",
    "capture_margin_m",
  )
  if (
    any(baseline[k] != candidate[k] for k in fixed)
    or baseline["support_handoff_dwell_steps"] != 10
    or baseline["capture_margin_m"] != 0.005
    or baseline["required_stand_steps"] != 100
    or not all(report["checked_pose_overlap"] for report in (baseline, candidate))
  ):
    raise ValueError(
      "Compare disjoint starts with the same fixed teachers, horizon and original gates"
    )

  def ordered(report: dict) -> list[dict]:
    rows = sorted(report["episodes"], key=lambda row: row["start_index"])
    if len(rows) != report["evaluated_starts"] or [
      r["start_index"] for r in rows
    ] != list(range(len(rows))):
      raise ValueError("Expected one completed evaluation per start")
    return rows

  old, new = ordered(baseline), ordered(candidate)
  if not old or [r["pose_class"] for r in old] != [r["pose_class"] for r in new]:
    raise ValueError("Expected the same physical starts for both policies")
  per_pose = {}
  for label in sorted({r["pose_class"] for r in old}):
    entry = {}
    for name, rows in (("baseline", old), ("specialist", new)):
      subset = [r for r in rows if r["pose_class"] == label]
      entry[name] = {
        key: n
        for key, n in prefix_metrics(subset).items()
        if key
        in (
          "starts",
          "supported",
          "handoff_triggered",
          "teacher_lift_completed",
          "stood",
        )
      }
    per_pose[label] = entry

  changed = {}
  for key in ("first_support_handoff_step", "stand_passed"):
    improved, regressed = [], []
    for a, b in zip(old, new, strict=True):
      if bool(b[key]) and not a[key]:
        improved.append(b["start_index"])
      if bool(a[key]) and not b[key]:
        regressed.append(b["start_index"])
    changed[key] = {"gained_start_indices": improved, "lost_start_indices": regressed}

  return {
    "baseline_update": baseline["update"],
    "specialist_update": candidate["update"],
    "evaluated_starts": len(old),
    "episode_steps": baseline["episode_steps"],
    "heldout_sha256": baseline["heldout_sha256"],
    "baseline": prefix_metrics(old),
    "specialist": prefix_metrics(new),
    "paired_changes": changed,
    "per_pose": per_pose,
  }


def run(cfg: Config) -> dict:
  if (
    cfg.basin_steps < 1
    or not math.isfinite(cfg.capture_margin_m)
    or cfg.capture_margin_m < 0
  ):
    raise ValueError(
      "Require positive basin dwell and finite nonnegative capture margin"
    )
  metadata = {
    "controller": "floor_actor_then_live_micro_and_deep",
    "support_handoff_dwell_steps": cfg.basin_steps,
    "capture_margin_m": cfg.capture_margin_m,
    "micro_checkpoint_sha256": digest(cfg.micro_checkpoint),
    "deep_starts_sha256": digest(cfg.deep_starts),
    "deep_checkpoint_sha256": digest(cfg.deep_checkpoint),
  }
  return recovery_fall_eval.run(
    cfg,
    evaluate_rows,
    experiment=metadata,
    allowed_goals=("floor_recovery", "support_handoff"),
  )


if __name__ == "__main__":
  run(tyro.cli(Config))
