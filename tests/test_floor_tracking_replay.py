"""The online prefix must grade the physical handoff and keep the original time budget."""

from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np

from supermimic.recovery_bridge_eval import Support
from supermimic.recovery_deep_distill import digest
from supermimic.recovery_floor_handoff import Attempt
from supermimic.recovery_floor_tracking import FloorTrackingParams
from supermimic.robot import Q1Robot

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"


def test_floor_quality_ranks_the_same_simultaneous_support_measurements(monkeypatch):
  monkeypatch.syspath_prepend(str(ROOT / "tools"))
  from probe_q1_floor_teacher import FloorWindow

  good = Support(0.19, (0.5, 0.5), (), 0.02, 0.02, 0.01, 0.02, 0.1, 0.9)
  flags = np.array([True, True, False])
  window = FloorWindow(3, 0.005)
  window.observe(1, flags, good)
  assert window.best == 1 / 3
  window.observe(2, flags, replace(good, capture_margin_m=0.004))
  window.observe(3, flags, replace(good, foot_load_bw=(0, 1)))
  partial_report = window.report()
  assert 1 / 3 < partial_report["best_floor_window_quality"] < 1
  assert partial_report["best_floor_window_failed_checks"] == {
    "capture_margin": 1,
    "insufficient_foot_load": 1,
  }
  assert partial_report["best_floor_window_end_state"]["foot_load_bw"] == (0, 1)
  for step in range(4, 7):
    window.observe(step, flags, good)
  assert window.best == 1 and window.end_step == 6 and not window.failed
  for margin in [float("nan"), None]:
    bad = FloorWindow(1, 0.005)
    bad.observe(1, flags, replace(good, capture_margin_m=margin))
    assert 0 <= bad.best < 1


def test_causal_floor_actions_and_hard_budget_from_a_settled_face_up_reset(
  tmp_path, monkeypatch
):
  monkeypatch.syspath_prepend(str(ROOT / "tools"))
  import probe_q1_floor_teacher as probe

  robot = Q1Robot(XML)
  with np.load(ROOT / "tools/q1_face_up_bridge_reference.npz") as ref:
    q, v = ref["qpos"][0], ref["qvel"][0]
  common = {
    "qpos": np.tile(q, (5, 1)),
    "qvel": np.tile(v, (5, 1)),
    "joint_target_rad": np.tile(q[7:], (5, 1)),
    "asset_sha256": robot.asset_sha256,
    "robot_name": "q1_v3",
    "root_quat_order": "wxyz",
    "robot_joint_names": robot.joint_names,
  }
  bank = tmp_path / "bank.npz"
  np.savez(bank, **common, pose_class=["face_up"] * 5)
  demo = tmp_path / "floor-demo.npz"
  np.savez(
    demo,
    **common,
    actions=np.zeros((5, 22)),
    actor_obs=np.zeros((5, robot.obs_dim)),
    phase_ids=[0, 0, 0, 1, 2],
    sample_alignment="pre_action",
    consecutive_standing_steps=100,
    fps=50.0,
    stand_passed=True,
  )
  cfg = probe.ProbeConfig(XML, bank, bank, bank, bank, bank, tmp_path / "traces")
  monkeypatch.setattr(
    probe,
    "controllers",
    lambda cfg, env, floor, meter: partial(
      Attempt, cfg, env, floor, meter, None, 15, 400, None, None
    ),
  )
  prefix = probe.Prefix(bank, 0, "target_tracking", np.ones((3, 22), np.float32))
  kwargs = dict(
    floor_params=FloorTrackingParams(joint_gain=0.21), floor_demo=demo, score_floor=True
  )
  seed = tmp_path / "native_seed.npz"
  (live,) = probe.verify_start(
    cfg, 1, "face_up", [prefix], save_pose_trace=True, floor_seed_path=seed, **kwargs
  )
  (lite,) = probe.verify_start(cfg, 1, "face_up", [prefix], lightweight=True, **kwargs)
  (archived,) = probe.verify_start(
    cfg, 1, "face_up", [prefix], save_pose_trace=True, score_floor=True
  )
  assert live["floor_action_budget"] == live["evaluated_steps"] == 3
  assert live["failure"] == "prefix_exhausted_before_handoff"
  assert live["floor_reference_sha256"] == digest(demo)
  assert live["best_floor_window_quality"] == lite["best_floor_window_quality"]
  assert live["best_floor_window_failed_checks"].get("nonfoot_contact", 0) >= 1
  assert live["floor_start_measurement"]["ground_links"]
  with np.load(seed, allow_pickle=False) as stored:
    assert stored["executed_steps"].item() == 3 and stored["start_index"].item() == 1
    assert stored["starts_sha256"].item() == digest(bank)
    assert stored["floor_reference_sha256"].item() == digest(demo)
    assert stored["targets"].shape == (3, 22)
    (seed_replay,) = probe.verify_start(
      replace(cfg, trace_dir=tmp_path / "from-seed"),
      1,
      "face_up",
      [probe.Prefix(seed, 0, "search", stored["actions"])],
      save_pose_trace=True,
    )
  with (
    np.load(seed_replay["pose_trace"]) as replay,
    np.load(live["pose_trace"]) as online,
  ):
    np.testing.assert_array_equal(replay["qpos"], online["qpos"])
  with np.load(live["pose_trace"]) as first, np.load(archived["pose_trace"]) as second:
    np.testing.assert_array_equal(first["qpos"][0], second["qpos"][0])
    assert not np.array_equal(first["qpos"][1:], second["qpos"][1:])
