import torch

from supermimic.recovery_clean import CleanMonitor


def test_contact_and_speed_failures_are_latched_per_trajectory_before_handoff():
  like = torch.zeros(4, dtype=torch.long)
  monitor = CleanMonitor(like)
  feet = torch.tensor([[1, 1, 0]] * 4, dtype=torch.bool)
  h = torch.full((4,), 0.35)
  body = torch.tensor([False, False, True, False])
  # Body support and a head already resting on the floor are legal at the start.
  for tick in range(1, 6):
    flags = feet.clone()
    flags[2] = torch.tensor([0, 0, 1])
    h[2] = 0.12
    monitor.update(tick, h, flags, like, like.bool(), like, body)
  assert monitor.failure.tolist() == [0, 0, 0, 0]
  assert monitor.armed.tolist() == [True, True, False, True]
  for tick in range(6, 9):
    flags = feet.clone()
    flags[0, 2] = True
    h[1] = 0.19
    speed = torch.tensor([0.0, 0.0, 15.0, 0.0])
    head = torch.tensor([False, False, False, True])
    monitor.update(tick, h, flags, speed, like.bool(), like, head)
  assert [monitor.reasons[i - 1] for i in monitor.failure.tolist()] == [
    "body_contact_after_lift",
    "fell_after_lift",
    "excess_joint_speed",
    "head_recontact",
  ]
  monitor.update(9, h, feet, like, like.bool(), like, body)
  assert (monitor.failure > 0).all()


def test_airborne_window_and_retry():
  like = torch.zeros(2, dtype=torch.long)
  monitor = CleanMonitor(like)
  for tick in range(1, 6):
    flags = torch.tensor([[0, 0, 0], [1, 1, 0]], dtype=torch.bool)
    monitor.update(
      tick,
      like.float(),
      flags,
      like,
      like.bool(),
      torch.tensor([0, int(tick == 3)]),
      like.bool(),
    )
    if tick == 4:
      assert monitor.failure[0] == 0
  assert [monitor.reasons[i - 1] for i in monitor.failure.tolist()] == [
    "airborne",
    "returned_to_floor_controller",
  ]
