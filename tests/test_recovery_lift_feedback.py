"""Physical conventions and neutral-controller parity for the feedback experiment."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic import recovery_lift_feedback as feedback
from supermimic import recovery_lift_tracking as tracking
from supermimic.recovery_bridge_eval import Support


def setup(monkeypatch):
  joints = np.arange(10).reshape(5, 2)
  targets = torch.linspace(-0.12, 0.22, 8)[:, None].repeat(1, 22)
  posture = np.tile([0.0, 0.0, 0.3], (8, 1))
  ref = feedback.FeedbackReference(targets, posture, joints)
  robot = SimpleNamespace(joint_limits=torch.tensor([[-0.4, 0.4]]).repeat(22, 1))
  env = SimpleNamespace(robot=robot, previous=targets[0].clone())
  data = SimpleNamespace(xmat=np.eye(3).reshape(1, 9), qpos=np.array([0.0, 0.0, 0.3]))
  meter = SimpleNamespace(scratch=data, torso=0)
  support = Support(0.3, (0.5, 0.5), (), 0.05, 0.05, 0, 0, 0, 1)
  for module in (feedback, tracking):
    monkeypatch.setattr(module, "current_target", lambda world: world.previous)
  return ref, env, meter, support


@pytest.mark.parametrize("field", list(feedback.PARAMETER_BOUNDS))
def test_parameters_reject_nonfinite_values(field):
  with pytest.raises(ValueError):
    feedback.FeedbackParams(**{field: float("nan")})


def test_neutral_matches_existing_nominal_without_modifying_reference(monkeypatch):
  ref, env, meter, support = setup(monkeypatch)
  untouched = ref.targets.clone()
  nominal_reference = tracking.LiftReference(ref.targets, torch.zeros(7, 22))
  old = tracking.LiftTracker("track_absolute_slow", nominal_reference)
  new = feedback.FeedbackTracker(feedback.FeedbackParams(), ref)
  for _ in range(25):
    env.previous[0] += 0.02  # Include setpoint catch-up and settling after phase end.
    support = replace(support, foot_load_bw=(0.1, 0.85))
    action = new.action(env, meter, support)
    torch.testing.assert_close(action, old.action(env, None, None), atol=0, rtol=0)
    env.previous += action[0].tanh() * feedback.TARGET_STEP_RAD
  torch.testing.assert_close(ref.targets, untouched, atol=0, rtol=0)


def test_height_and_load_feedback_are_bounded_and_mirror_by_side(monkeypatch):
  ref, env, meter, support = setup(monkeypatch)
  ref.targets.zero_()
  env.previous.zero_()
  meter.scratch.qpos[2] = 0.34
  params = feedback.FeedbackParams(height_gain=5, load_gain=0.16)
  poses = []
  for left, right in [(0.8, 0.2), (0.2, 0.8)]:
    controller = feedback.FeedbackTracker(params, ref)
    env.previous.zero_()
    for _ in range(60):
      cmd = controller.action(env, meter, replace(support, foot_load_bw=(left, right)))
      move = cmd[0].tanh() * feedback.TARGET_STEP_RAD
      assert float(move.abs().max()) <= feedback.TARGET_STEP_RAD + 1e-7
      env.previous += move
    poses.append(env.previous.clone())
  for pair in ref.joints:
    torch.testing.assert_close(poses[0][pair], poses[1][pair].flip(0))
  knee = poses[0][ref.joints[2]]
  assert 0 < knee[1] < knee[0] <= 0.22
  assert poses[0][10:].equal(torch.zeros(12))


def test_tilt_measurement_is_yaw_invariant_and_has_q1_signs():
  yaw, pitch, roll = 0.85, 0.20, -0.15
  cy, sy = np.cos(yaw), np.sin(yaw)
  cp, sp = np.cos(pitch), np.sin(pitch)
  cr, sr = np.cos(roll), np.sin(roll)
  yaw_matrix = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
  tilt = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array(
    [[1, 0, 0], [0, cr, -sr], [0, sr, cr]]
  )
  qpos = np.array([0.0, 0.0, 0.3])
  body = feedback._posture(SimpleNamespace(xmat=tilt.reshape(1, 9), qpos=qpos), 0)
  turned = feedback._posture(
    SimpleNamespace(xmat=(yaw_matrix @ tilt).reshape(1, 9), qpos=qpos), 0
  )
  np.testing.assert_allclose(body, turned)
  assert body[0] > 0 and body[1] < 0
