"""Exercise physical start generation and strict search archive provenance."""

import sys
from pathlib import Path

import numpy as np
import pytest

from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"


def test_neighborhood_recovers_reference_and_contains_distinct_settled_ground_poses(
  tmp_path,
):
  sys.path.insert(0, str(ROOT / "tools"))
  from probe_q1_floor_teacher import prepare_neighborhood

  robot = Q1Robot(XML)
  with np.load(ROOT / "tools/q1_face_up_bridge_reference.npz") as ref:
    q, v = ref["qpos"][0], ref["qvel"][0]
  # Only the initial physical state from this synthetic 3-row container is used.
  args = dict(
    qpos=np.tile(q, (3, 1)),
    qvel=np.tile(v, (3, 1)),
    joint_target_rad=np.tile(q[7:], (3, 1)),
    asset_sha256=robot.asset_sha256,
    robot_joint_names=robot.joint_names,
    robot_name="q1_v3",
    root_quat_order="wxyz",
    sample_alignment="pre_action",
    consecutive_standing_steps=100,
    fps=50.0,
    stand_passed=True,
    actions=np.zeros((3, 22)),
    actor_obs=np.zeros((3, robot.obs_dim)),
    phase_ids=np.arange(3),
  )
  demo = tmp_path / "demo.npz"
  np.savez(demo, **args)
  first, second = tmp_path / "a.npz", tmp_path / "b.npz"
  report = prepare_neighborhood(XML, demo, first, neighbors=3)
  assert prepare_neighborhood(XML, demo, second, neighbors=3) == report
  assert report["states"] == 4
  starts = RecoveryStarts.load(first, robot, "cpu")
  assert len(starts.states) == 4
  with np.load(first) as bank:
    np.testing.assert_array_equal(bank["qpos"][0], q)
    np.testing.assert_array_equal(bank["qvel"][0], v)
    np.testing.assert_array_equal(bank["joint_target_rad"][0], q[7:])
  for row in report["measurements"][1:]:
    assert len(row["ground_links"]) >= 1
    assert row["max_penetration_m"] <= 0.008
    assert 0.01 <= row["joint_rms_difference_rad"] <= 0.20
    assert row["rotation_difference_rad"] <= 0.17
  args["qpos"][:, 2] = 0.38
  np.savez(demo, **args)
  with pytest.raises(ValueError, match="physical floor start"):
    prepare_neighborhood(XML, demo, tmp_path / "bad.npz", neighbors=0)


def test_search_arms_and_provenance(tmp_path):
  sys.path.insert(0, str(ROOT / "tools"))
  from probe_q1_floor_teacher import read_prefixes

  path = tmp_path / "rank0.npz"
  np.savez(
    path,
    actions=np.zeros((2, 7, 22)),
    is_nominal=[True, False],
    start_indices=[2, 2],
    longest_ready_steps=[2, 4],
    starts_sha256="bank",
    demo_sha256="demo",
    asset_sha256="robot",
    fps=50,
  )
  rows = read_prefixes(path, "bank", "robot", "demo", 3)
  assert [(i, p.arm, p.expected_ready) for i, p in rows] == [
    (2, "target_tracking", 2),
    (2, "search", 4),
  ]
  with pytest.raises(ValueError, match="different start bank"):
    read_prefixes(path, "wrong", "robot", "demo", 3)
  with pytest.raises(ValueError, match="Search prefix reference"):
    read_prefixes(path, "bank", "robot", "wrong", 3)
