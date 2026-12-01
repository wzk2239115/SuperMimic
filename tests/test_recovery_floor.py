"""Floor recovery distinguishes episode starts, intermediate supports and standing."""

import math
from pathlib import Path

import torch

from supermimic.recovery_floor import FloorRecoveryEnv, FloorStartSampler
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot


def test_curriculum_mass_is_independent_of_rows_per_class():
  counts = (1, 9, 2, 5, 70)
  ids = torch.repeat_interleave(torch.arange(5), torch.tensor(counts))
  bank = RecoveryStarts(
    torch.zeros(len(ids), 57),
    ("face_down", "folded", "demo_prefix", "demo_micro", "demo_stand"),
    ids,
  )
  for stage, expected in (
    ("stand_from_support", [0.075, 0.075, 0.05, 0.20, 0.60]),
    ("random_falls", [0.40, 0.40, 0.12, 0.05, 0.03]),
  ):
    cdf = FloorStartSampler.build(bank, stage).cumulative
    mass = torch.diff(cdf, prepend=torch.zeros(1))
    for index, count in enumerate(counts):
      torch.testing.assert_close(
        mass[ids == index], torch.full((count,), expected[index] / count)
      )


def test_floor_success_requires_loaded_feet_and_extended_knees():
  xml = Path(__file__).resolve().parents[1] / "assets/q1_v3/xml/q1_v3_mc.xml"
  robot = Q1Robot(xml)
  state = torch.zeros(6, robot.state_dim)
  state[:, :29] = torch.from_numpy(robot.model.qpos0)
  bank = RecoveryStarts(state, ("face_up",), torch.zeros(6, dtype=torch.long))
  env = FloorRecoveryEnv(robot, bank, 6, "cpu")
  state[1, env.knees[1]] = 0.65
  env.support_contacts[:, :2] = True
  env.foot_load_bw.fill_(0.5)
  env.foot_load_bw[2, 0] = 0.04
  env.foot_load_bw[3, :] = 0.25
  env.support_contacts[4, 2] = True
  state[5, 3:5] = torch.tensor([math.cos(0.1), math.sin(0.1)])
  state[5, 7 + robot.joint_names.index("waist_roll_joint")] = 0.25
  assert env._is_standing(state).tolist() == [True, False, False, False, False, False]
