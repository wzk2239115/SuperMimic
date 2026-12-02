"""Independence of physical starts and reconstruction of their individual prefix commands."""

from pathlib import Path

import numpy as np
import pytest

from supermimic.recovery_env import TARGET_STEP_RAD
from supermimic.robot import Q1Robot

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"


def test_disjoint_check_excludes_only_source_and_recognizes_translated_fall(
  tmp_path, monkeypatch
):
  monkeypatch.syspath_prepend(str(ROOT / "tools"))
  from check_q1_lift_transfer import disjoint_neighbors

  q = np.zeros((5, 29))
  q[:, 3] = 1.0
  q[:, 7] = np.arange(5) * 0.02
  starts = tmp_path / "starts.npz"
  excluded = tmp_path / "excluded.npz"
  np.savez(starts, qpos=q)
  np.savez(excluded, qpos=q[:1])
  disjoint_neighbors(starts, [excluded])
  duplicate = q[-1:].copy()
  duplicate[:, :2] += 1.23
  duplicate[:, 3:7] *= -1
  np.savez(excluded, qpos=duplicate)
  with pytest.raises(ValueError, match="overlap"):
    disjoint_neighbors(starts, [excluded])


def test_per_start_prefix_begins_at_its_own_applied_target(tmp_path, monkeypatch):
  monkeypatch.syspath_prepend(str(ROOT / "tools"))
  from check_q1_lift_transfer import ProbeConfig, nominal_prefix

  robot = Q1Robot(XML)
  with np.load(ROOT / "tools/q1_face_up_bridge_reference.npz") as ref:
    meta = {
      k: ref[k]
      for k in ("asset_sha256", "robot_joint_names", "robot_name", "root_quat_order")
    }
    q = np.asarray(ref["qpos"][0])
    v = np.asarray(ref["qvel"][0])
  target = np.tile(q[7:], (2, 1)).astype(np.float32)
  shoulder = robot.joint_names.index("left_shoulder_pitch_joint")
  target[:, shoulder] += [-0.035, +0.035]
  bank = tmp_path / "starts.npz"
  np.savez(
    bank,
    **meta,
    qpos=np.tile(q, (2, 1)),
    qvel=np.tile(v, (2, 1)),
    joint_target_rad=target,
    pose_class=["face_up", "face_up"],
  )
  # Only the nominal prefix builder uses this three-phase format fixture.
  demo = tmp_path / "demo.npz"
  np.savez(
    demo,
    **meta,
    joint_target_rad=np.tile(q[7:], (3, 1)).astype(np.float32),
    sample_alignment="pre_action",
    consecutive_standing_steps=100,
    fps=50,
    stand_passed=True,
    actor_obs=np.zeros((3, robot.obs_dim), dtype=np.float32),
    actions=np.zeros((3, 22), dtype=np.float32),
    phase_ids=np.arange(3),
  )
  for i in (0, 1):
    out = tmp_path / str(i)
    out.mkdir()
    prefix = nominal_prefix(ProbeConfig(XML, bank, demo, demo, bank, bank, out), i, 12)
    assert prefix.actions.shape == (13, 22)
    signed_step = TARGET_STEP_RAD * np.tanh(prefix.actions[0, shoulder])
    np.testing.assert_allclose(
      signed_step, q[7 + shoulder] - target[i, shoulder], atol=1e-6
    )
    with np.load(prefix.source) as saved:
      assert saved["start_indices"].tolist() == [i]
      np.testing.assert_array_equal(prefix.actions, saved["actions"][0])
