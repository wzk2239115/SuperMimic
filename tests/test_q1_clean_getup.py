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


def test_cross_physics_acceptance_requires_the_same_start(monkeypatch):
  from pathlib import Path

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
  from search_q1_clean_8gpu import intersect_conditions

  def case(mu, passes):
    episodes = [
      dict(
        start_index=index,
        pose_class="face_up",
        stand_passed=ok,
        failure=None if ok else "fell_after_lift",
        stand_confirmed_step=700 if ok else None,
        longest_strict_stand_steps=500 if ok else 30,
      )
      for index, ok in enumerate(passes)
    ]
    return dict(
      heldout_sha256="bank",
      checkpoint_sha256="policy",
      settings={},
      episodes=episodes,
      per_pose_class={"face_up": {}},
      floor_friction=mu,
      physics_timestep_s=0.002,
      stand_passed=sum(passes),
    )

  pair = intersect_conditions(
    [case(0.4, [True, False, True]), case(0.8, [False, True, True])]
  )
  assert pair["stand_passed"] == 1
  assert [r["start_index"] for r in pair["episodes"] if r["stand_passed"]] == [2]
  assert pair["episodes"][0]["stand_confirmed_step"] is None
  assert pair["episodes"][0]["failed_conditions"][0]["friction"] == 0.8
