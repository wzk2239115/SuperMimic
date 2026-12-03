from dataclasses import replace
from pathlib import Path

import torch

from supermimic.recovery_balance import nominal_upright_target, upright_teacher_actions
from supermimic.recovery_bridge_eval import SupportMeter
from supermimic.recovery_fall_eval import strict_floor_standing
from supermimic.recovery_floor import FloorRecoveryEnv
from supermimic.recovery_side_settle import NativeSideController, Settings, SideSettler
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot


def make_env(n):
  robot = Q1Robot(Path(__file__).resolve().parents[1] / "assets/q1_v3/xml/q1_v3_mc.xml")
  state = torch.zeros(1, robot.state_dim)
  state[0, :29] = torch.from_numpy(robot.model.qpos0)
  bank = RecoveryStarts(state, ("face_up",), torch.zeros(1, dtype=torch.long))
  env = FloorRecoveryEnv(robot, bank, n, "cpu")
  env.reset(torch.arange(n), torch.zeros(n, dtype=torch.long))
  return env


def test_independent_handoffs_and_return_to_floor_without_resetting_pose():
  env = make_env(2)
  ctl = SideSettler(env, [Settings(retry=True), Settings()])
  feet = torch.ones(2, dtype=torch.bool)
  loads = torch.full((2, 2), 0.5)
  torso = torch.ones(2)
  policy = torch.full((2, env.action_dim), 0.37)
  for tick in range(1, 6):
    assert torch.equal(ctl.action(policy), policy)
    ctl.observe(tick, loads, feet, torso)
  assert ctl.first.tolist() == [5, 5]
  env.simulator.qpos[:, 2] = 0.29
  for tick in range(6, 14):
    assert ctl.trigger.tolist() == [5, 5]
    ctl.observe(tick, loads, ~feet, torso)
  assert ctl.trigger.tolist() == [0, 5]
  assert ctl.retries.tolist() == [1, 0]
  torch.testing.assert_close(ctl.action(policy)[0], policy[0])
  assert (env.simulator.qpos[:, 2] == 0.29).all()
  env.simulator.qpos[:, 2] = 0.415
  for tick in range(14, 19):
    ctl.observe(tick, loads, feet, torso)
  assert ctl.trigger.tolist() == [18, 5]
  assert ctl.first.tolist() == [5, 5]


def test_incumbent_ramp_and_opposite_responses_to_measured_foot_load():
  env = make_env(3)
  cfg = Settings(dwell=1)
  feedback = replace(cfg, load_gain=0.03)
  ctl = SideSettler(env, [cfg, feedback, feedback])
  loads = torch.tensor([[0.5, 0.5], [0.85, 0.15], [0.15, 0.85]])
  update = (loads, torch.ones(3, dtype=torch.bool), torch.ones(3))
  policy = torch.zeros_like(ctl.nominal)
  ctl.observe(1, *update)
  for tick in range(2, 9):
    ctl.observe(tick, *update)
  t = 8 / cfg.ramp
  target = torch.lerp(
    ctl.entry, nominal_upright_target(env).expand_as(ctl.entry), t * t * (3 - 2 * t)
  )
  control = ctl.action(policy)
  original = upright_teacher_actions(env, target)
  torch.testing.assert_close(control[0], original[0])
  delta = (control - original)[:, ctl.ankles]
  assert (delta[1] > 0).all() and (delta[2] < 0).all()


def test_native_handoff_from_upright_stays_strict_for_two_seconds():
  env = make_env(1)
  meter = SupportMeter(env)

  class UprightPolicy:
    def token_ids(self, obs):
      return torch.tensor([2])

    def deterministic(self, obs):
      return upright_teacher_actions(env, nominal_upright_target(env)[None])

  ctl = NativeSideController(
    env, UprightPolicy(), Settings(retry=True, load_gain=0.025)
  )
  obs, _ = env.observations()
  streak = 0
  for step in range(1, 151):
    action, _ = ctl.action(obs)
    obs, *_ = env.step(action)
    flags = env.support_contacts[0].numpy()
    support = meter.read() if flags[:2].all() and not flags[2] else None
    ctl.observe(step, flags, support)
    strict = support is not None and strict_floor_standing(env, meter, support)
    streak = streak + 1 if strict else 0
    if streak == 100:
      break
  assert (
    ctl.report()["handoff_step"] is not None
    and ctl.report()["return_to_floor_count"] == 0
  )
  assert streak == 100
