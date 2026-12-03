"""Replay the previous left and right tests with the original controller and count handoff failures."""

import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import median

from probe_q1_stand_settling import StandProbe, compare

from supermimic.recovery_crouch import _crouch_features
from supermimic.recovery_fall_eval import evaluate_rows, strict_floor_standing
from supermimic.robot import normalize_quat


class ObservedHandoff(StandProbe):
  def __init__(self, env, model, meter):
    super().__init__(env, model, meter, settle=True)
    self.pre = Counter()
    self.post = Counter()
    self.after_seen = False
    self.pre_frames = self.post_frames = 0
    self.post_measured = 0
    self.first_load_loss = None
    self.streak = self.longest = 0
    self.break_step = None
    self.break_checks = []

  def broken_checks(self, flags, support):
    env = self.env
    state = env.simulator.state()
    height, torso, knees = _crouch_features(env, state)
    up = 1 - 2 * normalize_quat(state[:, 3:7])[:, 1:3].square().sum(-1)
    ratio = (height / env.nominal_height).item()
    loads = env.foot_load_bw[0]
    checks = {
      "left_contact": flags[0],
      "right_contact": flags[1],
      "feet_only": not flags[2] and (support is None or not support.other_contacts),
      "height": 0.83 <= ratio <= 1.15
      and height.item() > 0.4
      and self.meter.live.qpos[2] > 0.4,
      "pelvis_upright": up.item() >= 0.94,
      "torso_upright": torso.item() >= 0.94
      and (support is None or support.torso_up_cos >= 0.94),
      "knees": (knees < 0.6).all().item()
      and (self.meter.live.qpos[env.knees] < 0.6).all(),
      "root_speed": state[0, 29:32].norm().item() <= 0.18,
      "root_spin": state[0, 32:35].norm().item() <= 0.40,
      "joint_speed": state[0, 35:57].abs().max().item() <= 0.80,
      "left_foot_load": loads[0].item() >= 0.08
      and (support is None or support.foot_load_bw[0] >= 0.08),
      "right_foot_load": loads[1].item() >= 0.08
      and (support is None or support.foot_load_bw[1] >= 0.08),
      "total_foot_load": loads.sum().item() >= 0.60
      and (support is None or sum(support.foot_load_bw) >= 0.60),
    }
    return [k for k, ok in checks.items() if not ok]

  def observe(self, step, flags, support):
    previous = self.trigger
    super().observe(step, flags, support)
    if support is not None and strict_floor_standing(self.env, self.meter, support):
      self.streak += 1
      if self.streak > self.longest:
        self.longest = self.streak
        self.break_step = None
        self.break_checks = []
    else:
      if self.streak and self.streak == self.longest and self.break_step is None:
        self.break_step = step
        self.break_checks = self.broken_checks(flags, support)
      self.streak = 0
    if (
      support is not None
      and support.loaded
      and not support.other_contacts
      and support.height_m >= 0.28
      and support.torso_up_cos >= 0.8
    ):
      self.after_seen = True
    if previous is None and self.after_seen:
      self.pre_frames += 1
      if support is None:
        self.pre["missing_bilateral_only_contact"] += 1
      else:
        env = self.env
        q = env.simulator.qpos[0]
        up = 1 - 2 * normalize_quat(q[3:7]).reshape(-1)[1:3].square().sum().item()
        self.pre.update(
          k
          for k, miss in {
            "foot_load": not support.loaded,
            "other_contact": bool(support.other_contacts),
            "height": support.height_m <= 0.4,
            "torso": support.torso_up_cos < 0.80,
            "pelvis": up < 0.94,
            "knees": not (q[env.knees] < 0.60).all().item(),
          }.items()
          if miss
        )
    if previous is not None:
      if self.first_load_loss is None and (
        support is None or not support.loaded or support.other_contacts
      ):
        self.first_load_loss = step - previous
      if step - previous <= 50:
        self.post_frames += 1
        self.post_measured += int(support is not None)
        # Count each check independently, including speed on frames without foot support.
        v = self.meter.live.qvel
        self.post.update(
          k
          for k, miss in {
            "left_contact": not flags[0],
            "right_contact": not flags[1],
            "other_contact": bool(flags[2])
            or (support is not None and bool(support.other_contacts)),
            "height": self.meter.live.qpos[2] <= 0.4,
            "joint_speed": abs(v[6:]).max() > 0.80,
            "root_spin": float(v[3:6] @ v[3:6]) > 0.4**2,
            "root_speed": float(v[:3] @ v[:3]) > 0.18**2,
            "torso_when_measured": support is not None and support.torso_up_cos < 0.94,
            "left_load_when_measured": support is not None
            and support.foot_load_bw[0] < 0.08,
            "right_load_when_measured": support is not None
            and support.foot_load_bw[1] < 0.08,
          }.items()
          if miss
        )

  def report(self):
    return {
      "handoff_step": self.trigger,
      "pre_frames": self.pre_frames,
      "pre_gate_misses": dict(self.pre),
      "first_second_frames": self.post_frames,
      "first_second_measured_load_frames": self.post_measured,
      "first_second_misses": dict(self.post),
      "first_load_loss_after_handoff": self.first_load_loss,
      "longest_hold_break_step": self.break_step,
      "longest_hold_break_checks": self.break_checks,
      "observed_longest_hold": self.longest,
    }


def replay_chunk(job):
  cfg, indices = job

  def factory(cfg, env, model, meter):
    return partial(ObservedHandoff, env, model, meter)

  return evaluate_rows(cfg, indices, set(), factory)


def summary(rows):
  stages = Counter()
  pre, breaks = Counter(), Counter()
  windows = {}
  horizon_limited = 0
  for r in rows:
    if r["failure"] == "simulation_or_policy_error":
      stage = "numeric_failure"
    elif r["stand_passed"]:
      stage = "stood"
    elif r["handoff_step"] is None:
      stage = "never_handed_off"
    elif r["first_strict_stand_step"] is None:
      stage = "handed_off_never_strict"
    else:
      stage = "reached_strict_without_full_hold"
    stages[stage] += 1
    if stage == "never_handed_off":
      pre.update(r["pre_gate_misses"])
    if r["handoff_step"] is not None:
      group = "stood" if r["stand_passed"] else "failed"
      window = windows.setdefault(
        group, dict(episodes=0, frames=0, measured_load_frames=0, misses=Counter())
      )
      window["episodes"] += 1
      window["frames"] += r["first_second_frames"]
      window["measured_load_frames"] += r["first_second_measured_load_frames"]
      window["misses"].update(r["first_second_misses"])
    if not r["stand_passed"] and r["longest_strict_stand_steps"] > 0:
      if r["longest_hold_break_step"] is not None:
        breaks.update(r["longest_hold_break_checks"])
      elif stage != "numeric_failure":
        horizon_limited += 1
  losses = [
    r["first_load_loss_after_handoff"]
    for r in rows
    if not r["stand_passed"] and r["first_load_loss_after_handoff"] is not None
  ]
  return dict(
    episodes=len(rows),
    outcomes=dict(stages),
    pre_frames=sum(
      r["pre_frames"]
      for r in rows
      if not r["stand_passed"] and r["handoff_step"] is None
    ),
    pre_gate_misses_on_never_handed_off=dict(pre),
    first_second_after_handoff=windows,
    failed_episodes_by_longest_hold_break=dict(breaks),
    failed_episodes_longest_hold_at_timeout=horizon_limited,
    failed_cases_losing_load_after_handoff=len(losses),
    median_ticks_to_first_load_loss=median(losses) if losses else None,
  )


def diagnose(cfg, archive, workers):
  picked = {
    r["start_index"]: r
    for r in archive["episodes"]
    if r["pose_class"] in ("left_side", "right_side")
  }
  indices = list(picked)
  if not indices:
    raise ValueError("Archived report contains no side-lying episodes")
  workers = min(len(indices), workers)
  if workers == 1:
    rows = replay_chunk((cfg, indices))
  else:
    with ProcessPoolExecutor(
      max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
      rows = [
        r
        for chunk in pool.map(
          replay_chunk, [(cfg, indices[i::workers]) for i in range(workers)]
        )
        for r in chunk
      ]
  for r in rows:
    old = picked[r["start_index"]]
    compare(old, r)
    if (
      r["handoff_step"] != old["handoff_step"]
      or r["observed_longest_hold"] != old["longest_strict_stand_steps"]
    ):
      raise ValueError(
        f"Original handoff or standing streak did not reproduce at start {r['start_index']}"
      )
  return {
    "by_side": {
      label: summary([r for r in rows if r["pose_class"] == label])
      for label in ("left_side", "right_side")
    },
    "episodes": rows,
  }
