"""Reproduce recorded Q1 test frames, then compare one fixed settling controller on validation falls."""

import argparse
import json
import tempfile
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import torch
from run_q1_floor_8gpu import XML

from supermimic.recovery_balance import nominal_upright_target, upright_teacher_actions
from supermimic.recovery_crouch import _crouch_features
from supermimic.recovery_deep_distill import digest
from supermimic.recovery_fall_eval import Config, evaluate_rows, strict_floor_standing
from supermimic.robot import normalize_quat


def joint_target(env):
  return (
    env.robot.default_q
    + env.simulator.context[:, env.robot.context_layout.motor_offset]
    + env.simulator.action_scale * env.simulator.last_action
  )


class StandProbe:
  stop_reason = None

  def __init__(self, env, model, meter, archive=None, settle=False):
    self.env, self.model, self.meter = env, model, meter
    self.archive = archive
    self.settle = settle
    self.trigger = None
    self.ready = 0
    self.tick = 0
    self.frames = 0
    self.shape_frames = 0
    self.failed = Counter()
    self.combinations = Counter()
    self.fastest = Counter()
    self.speed_samples = []
    self.integrated_loads = []
    self.torso_angles = []
    self.max_pose_error = 0.0
    if archive is not None:
      self.check_pose(0)

  def check_pose(self, tick):
    actual = self.meter.live.qpos.astype(np.float32)
    err = float(np.abs(actual - self.archive["qpos"][tick]).max())
    if not np.isfinite(err) or err > 2e-6:
      raise ValueError(f"Replay diverged at step {tick}, qpos max error {err}")
    self.max_pose_error = max(self.max_pose_error, err)

  def action(self, obs):
    if self.trigger is None:
      self.token = int(self.model.token_ids(obs).item())
      return self.model.deterministic(obs), self.token
    # Carry the current motor targets into a one-second smooth transition.
    t = min((self.tick - self.trigger + 1) / 50, 1.0)
    target = torch.lerp(self.entry, self.nominal, t * t * (3 - 2 * t))
    self.token = 2
    return upright_teacher_actions(self.env, target), self.token

  def observe(self, step, flags, support):
    self.tick = step
    if self.archive is not None:
      self.check_pose(step)
      if self.token != self.archive["token_ids"][step - 1] or not np.array_equal(
        flags, self.archive["floor_contacts"][step]
      ):
        raise ValueError(f"Replay contacts or token diverged at step {step}")
    if support is None:
      self.ready = 0
      return
    if self.settle:
      if self.trigger is None:
        env = self.env
        state = env.simulator.state()
        upright = 1 - 2 * normalize_quat(state[:, 3:7])[:, 1:3].square().sum(-1)
        ready = (
          support.loaded
          and not support.other_contacts
          and support.height_m > 0.40
          and support.torso_up_cos >= 0.80
          and upright.item() >= 0.94
          and (state[0, env.knees] < 0.60).all().item()
        )
        self.ready = self.ready + 1 if ready else 0
        if self.ready == 5:
          self.trigger = step
          self.entry = joint_target(env).clone()
          self.nominal = nominal_upright_target(env).view(1, -1)
      return
    if (
      self.archive is None
      or self.archive["lift_at"] is None
      or step < self.archive["lift_at"] + 4
    ):
      return
    self.frames += 1
    self.torso_angles.append(
      np.degrees(np.arccos(np.clip(support.torso_up_cos, -1, 1)))
    )
    env = self.env
    state = env.simulator.state()
    h, torso, knees = _crouch_features(env, state)
    up = 1 - 2 * normalize_quat(state[:, 3:7])[:, 1:3].square().sum(-1)
    ratio = h / env.nominal_height
    posture = (
      ((ratio >= 0.83) & (ratio <= 1.15)).item()
      and (h > 0.40).item()
      and (up >= 0.94).item()
      and (knees < 0.60).all().item()
      and support.height_m > 0.40
      and support.torso_up_cos >= 0.94
      and (self.meter.live.qpos[env.knees] < 0.60).all()
    )
    speed = state[0, 35:57].abs()
    loads = env.foot_load_bw[0]
    checks = {
      "env_torso_tilt": (torso >= 0.94).item(),
      "root_linear_speed": (state[0, 29:32].norm() <= 0.18).item(),
      "root_angular_speed": (state[0, 32:35].norm() <= 0.40).item(),
      "joint_speed": (speed.max() <= 0.80).item(),
      "substep_left_load": (loads[0] >= 0.08).item(),
      "substep_right_load": (loads[1] >= 0.08).item(),
      "substep_total_load": (loads.sum() >= 0.60).item(),
      "integrated_left_load": support.foot_load_bw[0] >= 0.08,
      "integrated_right_load": support.foot_load_bw[1] >= 0.08,
      "integrated_total_load": sum(support.foot_load_bw) >= 0.60,
      "integrated_other_contact": not support.other_contacts,
    }
    misses = [name for name, ok in checks.items() if not ok]
    if bool(posture and not misses) != strict_floor_standing(env, self.meter, support):
      raise RuntimeError(
        f"Diagnostic thresholds disagree with the original strict evaluator at step {step}"
      )
    if posture:
      self.shape_frames += 1
      self.failed.update(misses)
      self.combinations[" + ".join(misses) or "all_pass"] += 1
      self.speed_samples.append(float(speed.max()))
      self.integrated_loads.append(support.foot_load_bw)
      if not checks["joint_speed"]:
        self.fastest[env.robot.joint_names[int(speed.argmax())]] += 1

  def report(self):
    return dict(
      handoff_step=self.trigger,
      feet_only_after_lift=self.frames,
      posture_ticks=self.shape_frames,
      missed_checks=dict(self.failed),
      median_torso_tilt_deg=round(float(np.median(self.torso_angles)), 2)
      if self.torso_angles
      else None,
      median_integrated_foot_load_bw=np.round(
        np.median(self.integrated_loads, axis=0), 3
      ).tolist()
      if self.integrated_loads
      else None,
      most_common_simultaneous_failures=self.combinations.most_common(3),
      fastest_joint_on_speed_failures=self.fastest.most_common(3),
      median_max_joint_rad_s=float(np.median(self.speed_samples))
      if self.speed_samples
      else None,
      max_trace_error=self.max_pose_error,
    )

  def horizon_reason(self):
    return None  # Keep the native evaluation failure at the time limit.


def make_factory(archive=None, settle=False):
  def factory(cfg, env, model, meter):
    return partial(StandProbe, env, model, meter, archive, settle)

  return factory


def config(report, checkpoint, output):
  bank = Path(report["start_bank"])
  if digest(bank) != report["heldout_sha256"] or not report["checked_pose_overlap"]:
    raise ValueError(f"Expected original independently checked bank: {bank}")
  return Config(XML, bank, checkpoint, output, episode_steps=report["episode_steps"])


def compare(original, new):
  for key in (
    "pose_class",
    "start_index",
    "evaluated_steps",
    "first_supported_lift_step",
    "first_strict_stand_step",
    "first_bilateral_support_step",
    "stand_passed",
    "longest_strict_stand_steps",
    "token_steps",
  ):
    if original[key] != new[key]:
      raise ValueError(
        f"Archived and replayed {key} differ on start {original['start_index']}"
      )


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--run-dir", type=Path, required=True)
  run = p.parse_args().run_dir
  test = json.loads((run / "test.json").read_text())
  checkpoint = Path(test["checkpoint"])
  if digest(checkpoint) != test["checkpoint_sha256"]:
    raise ValueError("Checkpoint hash differs from test report")
  validation = json.loads(
    (run / "validation" / f"step_{test['update']}.json").read_text()
  )
  if (
    validation["checkpoint_sha256"] != test["checkpoint_sha256"]
    or validation["heldout_sha256"] == test["heldout_sha256"]
    or validation["training_sha256"] != test["training_sha256"]
  ):
    raise ValueError(
      "Expected separate validation/test reports from the same training run and checkpoint"
    )
  out = Path(tempfile.mkdtemp(prefix="stand-settling-", dir=run))
  cfg = config(test, checkpoint, out)
  diagnostic = []
  for row in test["episodes"]:
    if not row.get("trace") or any(
      r["pose_class"] == row["pose_class"] for r in diagnostic
    ):
      continue
    with np.load(row["trace"], allow_pickle=False) as data:
      if (
        int(data["start_index"]) != row["start_index"]
        or str(data["pose_class"]) != row["pose_class"]
      ):
        raise ValueError("Trace and test start differ")
      archive = {k: data[k] for k in ("qpos", "token_ids", "floor_contacts")}
    if len(archive["token_ids"]) != row["evaluated_steps"]:
      raise ValueError("Trace and test length differ")
    archive["lift_at"] = row["first_supported_lift_step"]
    result = evaluate_rows(cfg, [row["start_index"]], set(), make_factory(archive))[0]
    compare(row, result)
    diagnostic.append(result)
    print(
      json.dumps(
        {
          k: result[k]
          for k in (
            "pose_class",
            "start_index",
            "feet_only_after_lift",
            "posture_ticks",
            "missed_checks",
            "median_torso_tilt_deg",
            "median_integrated_foot_load_bw",
            "most_common_simultaneous_failures",
            "fastest_joint_on_speed_failures",
            "median_max_joint_rad_s",
          )
        }
      ),
      flush=True,
    )
  if len(diagnostic) != len(test["per_pose_class"]):
    raise ValueError("Missing recorded examples")
  (out / "diagnostic.json").write_text(
    json.dumps(diagnostic, indent=2, allow_nan=False)
  )
  # Preselect the first validation example in every class, independently of results.
  rows = {}
  for row in validation["episodes"]:
    rows.setdefault(row["pose_class"], row)
  picked = list(rows.values())
  ids = [row["start_index"] for row in picked]
  cfg = config(validation, checkpoint, out)
  original = evaluate_rows(cfg, ids, set())
  for archived, new in zip(picked, original, strict=True):
    compare(archived, new)
  modified = evaluate_rows(cfg, ids, set(), make_factory(settle=True))
  paired = [
    dict(
      pose_class=a["pose_class"],
      index=a["start_index"],
      handoff_step=b["handoff_step"],
      baseline_longest_strict_ticks=a["longest_strict_stand_steps"],
      settling_longest_strict_ticks=b["longest_strict_stand_steps"],
      baseline_stood=a["stand_passed"],
      settling_stood=b["stand_passed"],
    )
    for a, b in zip(original, modified, strict=True)
  ]
  result = dict(
    checkpoint_update=test["update"],
    checkpoint_sha256=test["checkpoint_sha256"],
    validation_sha256=validation["heldout_sha256"],
    tested=len(paired),
    handoffs=sum(r["handoff_step"] is not None for r in paired),
    baseline_stood=sum(r["baseline_stood"] for r in paired),
    settling_stood=sum(r["settling_stood"] for r in paired),
    paired=paired,
  )
  (out / "validation-pair.json").write_text(
    json.dumps(result, indent=2, allow_nan=False)
  )
  print(json.dumps(result), flush=True)
  print(f"诊断与同起点对照目录 {out}", flush=True)


if __name__ == "__main__":
  main()
