"""A micro-controller change must preserve its prefix and the original phase gates."""

from functools import partial
from pathlib import Path

import numpy as np
import torch
from test_recovery_prefix_search import low_support

from supermimic.recovery_floor_handoff import Attempt
from supermimic.recovery_lift_tracking import LiftReference
from supermimic.robot import Q1Robot

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"


def test_tracking_branches_only_after_ten_shared_frames_and_saves_aligned_failure(
  tmp_path, monkeypatch
):
  monkeypatch.syspath_prepend(str(ROOT / "tools"))
  import probe_q1_floor_teacher as probe

  robot = Q1Robot(XML)
  pose, target = low_support(robot)
  state_file = tmp_path / "crouch.npz"
  # A low-crouch test start makes the original 10-frame gate reproducible.
  # Skip only the production floor-start check for this control.
  np.savez(
    state_file,
    robot_name="q1_v3",
    root_quat_order="wxyz",
    asset_sha256=robot.asset_sha256,
    robot_joint_names=robot.joint_names,
    qpos=np.stack([pose, pose]),
    qvel=np.zeros((2, 28)),
    joint_target_rad=np.stack([target, target]),
    pose_class=["low_support"] * 2,
  )
  monkeypatch.setattr(probe, "floor_measurement", lambda *args: None)

  # Freeze the baseline motor setpoint; the tracking variant moves the right shoulder.
  class Hold:
    def deterministic(self, obs):
      return obs.new_zeros((1, 22))

  def controllers(cfg, env, floor, meter):
    return partial(Attempt, cfg, env, floor, meter, Hold(), 15, 4, None, None)

  monkeypatch.setattr(probe, "controllers", controllers)
  setpoints = torch.tensor(target, dtype=torch.float32).repeat(5, 1)
  setpoints[1:, robot.joint_names.index("right_shoulder_roll_joint")] += 0.15
  ref = LiftReference(setpoints, torch.zeros((4, 22)))
  monkeypatch.setattr(probe.LiftReference, "load", lambda *args: ref)
  cfg = probe.ProbeConfig(
    XML,
    state_file,
    state_file,
    state_file,
    state_file,
    state_file,
    tmp_path / "results",
  )
  prefix = probe.Prefix(
    state_file, 0, "target_tracking", np.zeros((40, 22), dtype=np.float32)
  )
  rows = [
    probe.verify_start(
      cfg, 1, "low_support", [prefix], micro_variant=v, save_pose_trace=True
    )[0]
    for v in ("original_micro", "track_absolute")
  ]
  traces = []
  for row in rows:
    assert not row["stand_passed"]
    assert row["first_support_handoff_step"] == 10
    assert row["last_micro_measurement"]["step"] == row["evaluated_steps"]
    assert len(row["last_micro_measurement"]["contact_flags"]) == 3
    assert row["peak_supported_micro_height_m"] > 0.28
    with np.load(row["pose_trace"]) as record:
      assert len(record["qpos"]) == row["evaluated_steps"] + 1
      assert record["phase_ids"].tolist() == [0] * 10 + [1] * (
        row["evaluated_steps"] - 10
      )
      traces.append(record["qpos"])
  assert rows[0]["pose_trace"] != rows[1]["pose_trace"]
  np.testing.assert_array_equal(traces[0][:11], traces[1][:11])
  assert not np.array_equal(traces[0][11], traces[1][11])
