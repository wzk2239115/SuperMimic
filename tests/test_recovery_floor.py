"""Floor recovery distinguishes episode starts, intermediate supports and standing."""

import math
from pathlib import Path

import torch

from supermimic.recovery_clean import CleanMonitor
from supermimic.recovery_floor import (
  FloorRecoveryEnv,
  FloorStartSampler,
  floor_difficulty,
  posture_features,
)
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot


def test_clean_failure_latch_clears_only_for_recycled_worlds():
  ages = torch.tensor([11, 57])
  monitor = CleanMonitor(ages)
  feet = torch.tensor([[True, True, False]] * 2)
  no = torch.zeros(2, dtype=torch.bool)
  for _ in range(3):
    monitor.update(
      ages, torch.full((2,), 0.4), feet, torch.full((2,), 14.0), no, no, no
    )
  assert monitor.failure.tolist() == [1, 1]
  monitor.reset(torch.tensor([0]))
  assert monitor.first_lift.tolist() == [0, 57]
  monitor.update(ages, torch.full((2,), 0.18), feet, torch.zeros(2), no, no, no)
  assert monitor.failure.tolist() == [0, 1]
  assert monitor.armed.tolist() == [False, True]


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


def test_guided_curriculum_expands_to_all_starts_in_each_class():
  ids = torch.tensor([0] * 4 + [1] * 4 + [2, 3, 4])
  states = torch.zeros(len(ids), 57)
  states[:, 3] = 1
  states[:8, 7] = torch.arange(4, dtype=torch.float32).repeat(2)
  bank = RecoveryStarts(
    states, ("face_up", "folded", "demo_prefix", "demo_micro", "demo_stand"), ids
  )
  difficulty = floor_difficulty(bank)
  early = FloorStartSampler.build(bank, "stand_from_support", difficulty).cumulative
  late = FloorStartSampler.build(bank, "random_falls", difficulty).cumulative
  early = torch.diff(early, prepend=torch.zeros(1))
  late = torch.diff(late, prepend=torch.zeros(1))
  for first in (0, 4):
    assert early[first] > 0.9 * 0.075
    assert torch.all(early[first : first + 4] > 0)
    torch.testing.assert_close(early[first : first + 4].sum(), torch.tensor(0.075))
    torch.testing.assert_close(late[first : first + 4], torch.full((4,), 0.1))


def test_posture_distance_ignores_heading_and_position_but_separates_back_and_belly():
  states = torch.zeros(3, 29)
  states[:, 2] = 0.18
  # A prone 90-degree pitch, the same pose after world yaw, then opposite pitch.
  c = math.sqrt(0.5)
  states[:, 3:7] = torch.tensor([[c, 0, c, 0], [0.5, -0.5, 0.5, 0.5], [c, 0, -c, 0]])
  states[1, :2] = torch.tensor([7.0, -4.0])
  a, b, opposite = posture_features(states)
  torch.testing.assert_close(a, b)
  assert (a - opposite).square().sum() > 3.9


def test_settling_sampling_keeps_complete_falls_and_stages_even_with_sparse_entries():
  from supermimic.recovery_floor import settling_sampler

  names = (
    "face_up",
    "folded",
    "settle_face_up",
    "settle_folded",
    "demo_stand",
    "demo_prefix",
  )
  ids = torch.repeat_interleave(torch.arange(6), torch.tensor([2, 4, 1, 3, 5, 10]))
  starts = RecoveryStarts(torch.zeros(len(ids), 57), names, ids)
  for focus, expected in [
    (True, [0.15, 0.15, 0.30, 0.30, 0.10, 0.0]),
    (False, [0.275, 0.275, 0.175, 0.175, 0.10, 0.0]),
  ]:
    cdf = settling_sampler(starts, focus).cumulative
    mass = torch.diff(cdf, prepend=torch.zeros(1))
    for i, total in enumerate(expected):
      torch.testing.assert_close(mass[ids == i].sum(), torch.tensor(total))
