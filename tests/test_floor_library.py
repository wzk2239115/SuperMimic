from pathlib import Path

import numpy as np


def test_three_libraries_expose_a_change_that_came_from_the_new_demonstrations(
  tmp_path, monkeypatch
):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
  from expand_q1_floor_8gpu import grouped_results

  bank = tmp_path / "starts.npz"
  np.savez(
    bank,
    pose_class=["face_up", "face_up", "right_side", "folded"],
    start_kind=["exact_reference", "nearby", "independent", "independent"],
  )

  def row(ok):
    return dict(
      first_support_handoff_step=20 if ok else None,
      first_micro_lift_step=50 if ok else None,
      stand_passed=ok,
    )

  pairs = [
    dict(start_index=i, nominal=row(a), demonstrations=row(b), selected=row(c))
    for i, (a, b, c) in enumerate(
      [(False, True, True), (False, False, True), (True, True, False)], 1
    )
  ]
  report = grouped_results(bank, pairs)
  assert report["nearby"]["paired_stands"]["gained"] == [1]
  assert not report["nearby"]["paired_stands_vs_development_library"]["gained"]
  independent = report["independent"]
  assert independent["per_pose_class"]["right_side"]["expanded"]["stood"] == 1
  assert independent["per_pose_class"]["folded"]["expanded"]["stood"] == 0
  assert (
    independent["paired_stands"]["both"] == independent["paired_stands"]["neither"] == 0
  )


def test_only_a_demonstration_whose_closed_loop_replay_stands_is_admitted(
  tmp_path, monkeypatch
):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
  from types import SimpleNamespace

  import expand_q1_floor_8gpu as lib

  from supermimic import recovery_token_actor, robot

  monkeypatch.setattr(robot, "Q1Robot", lambda _: object())
  monkeypatch.setattr(recovery_token_actor, "load_demonstration", lambda *args: None)

  def yes(n):
    return dict(stand_passed=True, trace=str(tmp_path / n))

  calls = []

  def replay(cfg, index, lift, floor, path, *args, **kwargs):
    calls.append(path.name)
    return {
      "stand_passed": path.name == "stable",
      "failure": None if path.name == "stable" else "lost_support",
    }

  monkeypatch.setattr(lib, "live", replay)
  added, checks = lib.admit(
    SimpleNamespace(robot_xml=None),
    3,
    None,
    None,
    200,
    tmp_path,
    {"stand_passed": False},
    [yes("brittle"), yes("stable")],
  )
  assert calls == ["brittle", "stable"] and added == str(tmp_path / "stable")
  assert [v["stood"] for v in checks] == [False, True]
