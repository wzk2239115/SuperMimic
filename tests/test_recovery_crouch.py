"""The crouch handoff distinguishes support from merely raising the pelvis."""

from pathlib import Path

import torch

from supermimic.recovery_crouch import CrouchRecoveryEnv, supported_crouch
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot


def test_crouch_gate_requires_support_bent_knees_and_low_speed():
  xml = Path(__file__).resolve().parents[1] / "assets/q1_v3/xml/q1_v3_mc.xml"
  robot = Q1Robot(xml)
  state = torch.zeros(6, robot.state_dim)
  state[:, 2:4] = torch.tensor([0.38, 1.0])
  knees = [
    7 + robot.joint_names.index(f"{side}_knee_joint") for side in ("left", "right")
  ]
  state[:, knees] = 1.18
  state[1, 2] = 0.18
  state[2, knees] = 0.2
  state[3, 32] = 0.5
  starts = RecoveryStarts(state, ("crouched",), torch.zeros(6, dtype=torch.long))
  env = CrouchRecoveryEnv(robot, starts, 6, "cpu")
  env.support_contacts[:, :2] = True
  env.support_contacts[4, 2] = True
  env.support_contacts[5, 0] = False

  assert supported_crouch(env, state).tolist() == [
    True,
    False,
    False,
    False,
    False,
    False,
  ]
  potential = env._stand_potential(state)
  assert potential[0] > potential[1]
  assert potential[0] > potential[2]
