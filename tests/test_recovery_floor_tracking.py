"""Timing, native neutral replay and pose corrections for a simulated floor prefix."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic import recovery_floor_tracking as tracking
from supermimic.recovery_basin import BasinRecoveryEnv
from supermimic.recovery_bridge_eval import SupportMeter
from supermimic.recovery_env import TARGET_STEP_RAD
from supermimic.recovery_prefix_search import roll
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"


def test_native_neutral_reproduces_the_nominal_prefix_from_a_different_setpoint(
  tmp_path,
):
  robot = Q1Robot(XML)
  with np.load(ROOT / "tools/q1_face_up_bridge_reference.npz") as bank:
    q, v, commands = bank["qpos"], bank["qvel"], bank["targets_rad"][:7]
  limits = robot.joint_limits.numpy()
  start_target = np.clip(q[:, 7:] + 0.011, limits[:, 0], limits[:, 1])
  common = dict(
    robot_name="q1_v3",
    root_quat_order="wxyz",
    asset_sha256=robot.asset_sha256,
    robot_joint_names=robot.joint_names,
  )
  start_file, demo = tmp_path / "floor.npz", tmp_path / "format_fixture.npz"
  np.savez(
    start_file,
    **common,
    pose_class=["face_up"],
    qpos=q,
    qvel=v,
    joint_target_rad=start_target,
  )
  # These tiny samples exercise the file format/physical floor actions only.
  n = len(commands) - 2
  np.savez(
    demo,
    **common,
    qpos=np.repeat(q, len(commands), axis=0),
    qvel=np.repeat(v, len(commands), axis=0),
    joint_target_rad=commands,
    actions=np.zeros_like(commands),
    actor_obs=np.zeros((len(commands), robot.obs_dim)),
    stand_passed=True,
    consecutive_standing_steps=100,
    sample_alignment="pre_action",
    fps=50,
    phase_ids=[0] * n + [1, 2],
  )
  ref = tracking.FloorReference.load(demo, robot)
  env = BasinRecoveryEnv(
    robot, RecoveryStarts.load(start_file, robot, "cpu"), 1, "cpu", 40, 10
  )
  meter = SupportMeter(env)
  _, _, archived = roll(env, 0, ref.targets[1:], ref.actions, torch.zeros(1, 1, 22), 4)
  final = meter.live.qpos.copy()
  env.reset(torch.tensor([0]), torch.tensor([0]))
  ctrl = tracking.FloorTracker(tracking.FloorTrackingParams(), ref)
  assert ctrl.budget(4) == len(archived[0]) == n + 4
  for command in archived[0]:
    actual = ctrl.action(env, meter)
    torch.testing.assert_close(command, actual[0], rtol=0, atol=0)
    env.step(actual)
  np.testing.assert_array_equal(meter.live.qpos, final)
  env.reset(torch.tensor([0]), torch.tensor([0]))
  delayed = tracking.FloorTracker(
    tracking.FloorTrackingParams(
      phase_rate=0.8,
      phase_lock=0.75,
      joint_gain=0.3,
      tilt_gain=0.25,
      velocity_gain=0.03,
      start_fraction=0.6,
    ),
    ref,
  )
  assert delayed.nominal_ticks == 3
  for command in archived[0, :3]:
    actual = delayed.action(env, meter)
    torch.testing.assert_close(command, actual[0], rtol=0, atol=0)
    env.step(actual)
  cmd = delayed.action(env, meter)
  assert delayed.phase != 4 and not torch.equal(cmd[0], archived[0, 3])


def test_clock_catches_up_and_slows_down_on_monotone_motion():
  n = 20
  joints = np.repeat(np.arange(n + 1)[:, None] * 0.08, 22, axis=1)
  ref = tracking.FloorReference(
    torch.zeros(n + 1, 22),
    torch.zeros(n, 22),
    joints,
    np.zeros_like(joints),
    np.tile([0, 0, 1.0], (n + 1, 1)),
    np.full(n + 1, 0.16),
    np.zeros((3, 22)),
  )
  ctrl = tracking.FloorTracker(tracking.FloorTrackingParams(phase_lock=1.0), ref)
  ctrl.phase = 10.0
  q = np.r_[[0.0, 0.0, 0.16, 1.0, 0.0, 0.0, 0.0], joints[7]]
  assert ctrl._advance(q, ref.up[7], 1.0) == 10.5
  q[7:] = joints[13]
  assert ctrl._advance(q, ref.up[13], 1.0) == 11.5


def test_live_joint_feedback_uses_actual_state_and_respects_slew(monkeypatch):
  ref = tracking.FloorReference(
    torch.zeros(3, 22),
    torch.zeros(2, 22),
    np.zeros((3, 22)),
    np.zeros((3, 22)),
    np.tile([0.0, 0.0, 1.0], (3, 1)),
    np.ones(3),
    np.zeros((3, 22)),
  )
  robot = SimpleNamespace(joint_limits=torch.tensor([[-1.0, 1.0]]).repeat(22, 1))
  env = SimpleNamespace(robot=robot)
  meter = SimpleNamespace(
    live=SimpleNamespace(
      qpos=np.r_[[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], np.zeros(22)], qvel=np.zeros(28)
    )
  )
  monkeypatch.setattr(tracking, "current_target", lambda env: torch.zeros(22))
  original = ref.targets.clone()
  params = tracking.FloorTrackingParams(joint_gain=0.5, velocity_gain=0.01)
  for sign in (-1.0, 1.0):
    meter.live.qpos[7:] = sign
    action = tracking.FloorTracker(params, ref).action(env, meter)
    assert torch.all(-sign * action > 0)
    assert (TARGET_STEP_RAD * action.tanh()).abs().max() <= TARGET_STEP_RAD
  assert torch.equal(original, ref.targets)


def test_body_up_is_yaw_and_quaternion_sign_invariant():
  theta = 0.43
  a, b = np.cos(theta / 2), np.sin(theta / 2)
  yaw = 1.4
  c, s = np.cos(yaw / 2), np.sin(yaw / 2)
  level = tracking._body_up(np.array([a, 0, b, 0]))
  turned = tracking._body_up(-np.array([c * a, -s * b, c * b, s * a]))
  np.testing.assert_allclose(level, turned, atol=1e-14)
  assert (level[0] < 0) and (level[2] > 0)
  with pytest.raises(ValueError):
    tracking.FloorTrackingParams(phase_rate=float("nan"))
