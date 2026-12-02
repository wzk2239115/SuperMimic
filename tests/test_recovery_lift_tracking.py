"""Check the physical action, timing and alignment of the micro-lift variants."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic import recovery_lift_tracking as lift


class Policy:
  def __init__(self, value):
    self.value = value
    self.observed = None

  def deterministic(self, obs):
    self.observed = obs
    return self.value


def reference():
  targets = torch.tensor([[0.0], [0.02], [0.04]]).expand(3, 22)
  actions = ((targets[1:] - targets[:-1]) / lift.TARGET_STEP_RAD).atanh()
  return lift.LiftReference(targets, actions)


def world(previous):
  limits = torch.tensor([[-1.0, 1.0]]).expand(22, 2)
  return SimpleNamespace(robot=SimpleNamespace(joint_limits=limits), previous=previous)


def test_reference_includes_first_stand_setpoint_but_no_stand_action(
  tmp_path, monkeypatch
):
  path = tmp_path / "alignment.npz"
  targets = torch.arange(5.0)[:, None].expand(5, 22)
  np.savez(path, joint_target_rad=targets.numpy())
  actions = torch.arange(10.0, 15.0)[:, None].expand(5, 22)
  rows = tuple(torch.tensor(x) for x in ([0], [1, 2], [3, 4]))
  monkeypatch.setattr(
    lift,
    "load_demonstration",
    lambda *args: SimpleNamespace(phase_rows=rows, actions=actions),
  )
  sample = lift.LiftReference.load(path, None)
  torch.testing.assert_close(sample.targets, targets[1:4])
  torch.testing.assert_close(sample.actions, actions[1:3])


def test_original_returns_live_policy_command_without_change():
  expected, obs = torch.randn(1, 22), torch.randn(1, 72)
  policy = Policy(expected)
  tracker = lift.LiftTracker(lift.BASELINE, reference())
  assert tracker.action(None, obs, policy) is expected and policy.observed is obs


@pytest.mark.parametrize(
  "name,first_target",
  [
    ("track_absolute", 0.02),
    ("track_absolute_slow", 0.013),
    ("track_relative_fade", 0.035),
  ],
)
def test_tracking_uses_entry_target_interpolation_and_holds_final(
  monkeypatch, name, first_target
):
  monkeypatch.setattr(lift, "current_target", lambda env: env.previous)
  env = world(torch.full((22,), 0.03))
  tracker = lift.LiftTracker(name, reference())
  for step in range(8):
    command = tracker.action(env, None, None)
    assert command.shape == (1, 22) and torch.isfinite(command).all()
    env.previous = env.previous + lift.TARGET_STEP_RAD * command[0].tanh()
    if step == 0:
      torch.testing.assert_close(env.previous, torch.full((22,), first_target))
  torch.testing.assert_close(env.previous, torch.full((22,), 0.04))


def test_blend_averages_applied_motion_at_joint_limit(monkeypatch):
  monkeypatch.setattr(lift, "current_target", lambda env: env.previous)
  ref = lift.LiftReference(
    torch.tensor([[1.0], [0.97]]).expand(2, 22), torch.zeros(1, 22)
  )
  tracker = lift.LiftTracker("track_feedback_blend", ref)
  env = world(torch.ones(22))
  policy = Policy(torch.full((1, 22), 9.0))
  obs = torch.randn(1, 72)
  action = tracker.action(env, obs, policy)
  assert policy.observed is obs
  # Outward feedback at the upper limit cannot move; tracking asks for -.03 rad.
  torch.testing.assert_close(
    action[0].tanh() * lift.TARGET_STEP_RAD, torch.full((22,), -0.015)
  )


def test_entry_ramp_limits_offset_correction_for_short_recording(monkeypatch):
  monkeypatch.setattr(lift, "current_target", lambda env: env.previous)
  ref = lift.LiftReference(torch.zeros(3, 22), torch.zeros(2, 22))
  env = world(torch.full((22,), 0.58))
  tracker = lift.LiftTracker("track_entry_ramp", ref)
  for tick in range(60):
    motion = tracker.action(env, None, None)[0].tanh() * lift.TARGET_STEP_RAD
    assert motion.abs().max() <= 0.8 / 50 + 1e-6
    env.previous = env.previous + motion
    if tick == 1:
      assert (env.previous > 0.55).all()
  torch.testing.assert_close(env.previous, torch.zeros(22))


def test_calibrated_lift_anchors_once_at_handoff_and_advances_route_clock(monkeypatch):
  anchors, commands, calls = [], [], []
  env = world(torch.zeros(22))
  teacher = object()

  def anchor(world, source):
    anchors.append((world, source))
    return torch.tensor([2]), 0

  def command(source, row, tick):
    commands.append((source, row.item(), tick))
    return torch.tensor(tick)

  def policy(obs, target, previous):
    calls.append((obs, target, previous.clone()))
    return previous

  monkeypatch.setattr(lift, "deep_bridge_anchor", anchor)
  monkeypatch.setattr(lift, "deep_support_command", command)
  monkeypatch.setattr(lift, "current_target", lambda env: env.previous)
  controller = SimpleNamespace(teacher=teacher, deep=policy)
  tracker = lift.LiftTracker(lift.DEEP_ROUTE, None, deep_controller=controller)
  obs = torch.randn(1, 72)
  for tick in range(2):
    env.previous.fill_(tick + 1)
    action = tracker.action(env, obs, None)
    torch.testing.assert_close(action[0], env.previous)
  assert anchors == [(env, teacher)]
  assert commands == [(teacher, 2, lift.INITIAL_HOLD_STEPS + i) for i in range(2)]
  assert all(o is obs for o, _, _ in calls)
