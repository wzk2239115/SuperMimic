"""Physical goals draw resets by pose and exclude downstream teacher states."""

import torch

from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_train import support_start_sampler


def test_handoff_sampler_balances_classes_and_excludes_lift_and_stand():
  labels = (
    "folded",
    "face_up",
    "approach_face_up",
    "approach_folded",
    "demo_prefix",
    "demo_micro",
    "demo_stand",
  )
  counts = torch.tensor([5, 1, 3, 1, 6, 2, 8])
  ids = torch.repeat_interleave(torch.arange(len(labels)), counts)
  bank = RecoveryStarts(torch.zeros(len(ids), 57), labels, ids)
  cdf = support_start_sampler(bank).cumulative
  mass = cdf.diff(prepend=torch.zeros(1))
  by_class = torch.zeros(len(labels)).index_add_(0, ids, mass)
  torch.testing.assert_close(
    by_class, torch.tensor([0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0])
  )


def test_handoff_sampler_redistributes_when_no_approach_was_observed():
  bank = RecoveryStarts(
    torch.zeros(2, 57), ("face_down", "demo_prefix"), torch.arange(2)
  )
  torch.testing.assert_close(
    support_start_sampler(bank).cumulative, torch.tensor([2 / 3, 1.0])
  )
