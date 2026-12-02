from pathlib import Path

import numpy as np


def test_reference_selection_depends_on_pose_and_is_invariant_to_global_yaw(
  tmp_path, monkeypatch
):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
  from q1_floor_references import choose_floor_demo

  source, alternate, start = [
    tmp_path / f"{name}.npz" for name in ("source", "other", "bank")
  ]
  q = np.zeros(29)
  q[2:7] = [0.16, 0.5, 0.5, -0.5, 0.5]
  a = q.copy()
  a[7:] = 0.22
  # Left-multiply the alternate's orientation by a pi rotation about global z.
  b = a.copy()
  w, x, y, z = a[3:7]
  b[:2] = [3, 5]
  b[3:7] = [-z, -y, x, w]
  for path, array in ((source, [q]), (alternate, [a]), (start, [q, b])):
    np.savez(path, qpos=array)
  assert choose_floor_demo(start, 0, source, alternate, "nearest") == source
  assert choose_floor_demo(start, 1, source, alternate, "nearest") == alternate
  assert choose_floor_demo(start, 1, source, alternate, "original") == source


def test_only_an_additional_stand_with_all_previous_stands_preserved_can_qualify(
  monkeypatch,
):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
  from search_q1_floor_tracking import merit

  def row(stood, support=False):
    return dict(
      stand_passed=stood,
      first_support_handoff_step=10 if stood or support else None,
      first_micro_lift_step=30 if stood else None,
      longest_basin_steps=10 if stood or support else 0,
      best_floor_window_quality=0.6 if support else 0.1,
    )

  base = [row(True), row(False), row(False)]
  assert merit([row(True), row(True), row(False)], base)[0] == 1
  assert merit([row(False), row(True), row(True)], base)[0] == 0
  assert merit([row(True), row(False, True), row(False, True)], base)[0] == 0
