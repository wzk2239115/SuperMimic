"""Both rollout panels retain their measured terminal pose on the shared timeline."""

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "assets/q1_v3/xml/q1_v3_mc.xml"


def test_different_episode_lengths_hold_shorter_terminal_state(tmp_path, monkeypatch):
  monkeypatch.syspath_prepend(str(ROOT / "tools"))
  from render_q1_lift_pair import render_lift_pair

  model = mujoco.MjModel.from_xml_path(str(XML))
  qpos = np.tile(model.qpos0, (12, 1))
  qpos[:, 2] += np.arange(12) / 60

  def trace(end):
    path = tmp_path / f"{end}.npz"
    np.savez(path, qpos=qpos[: end + 1], fps=50)
    return dict(
      start_index=3,
      pose_trace=path,
      evaluated_steps=end,
      micro_variant="fixture",
      first_support_handoff_step=4,
      first_micro_lift_step=None,
      stand_passed=False,
      failure="micro_lift_teacher_timeout",
    )

  file = tmp_path / "pair.gif"
  render_lift_pair(XML, trace(5), trace(11), file)
  with Image.open(file) as image:
    elapsed = 0
    frames = {}
    for i in range(image.n_frames):
      image.seek(i)
      frames[elapsed] = np.array(image.convert("RGB"))
      elapsed += image.info["duration"]
    assert elapsed == 11 * 20 + 900
    left = frames[100].shape[1] // 2
    np.testing.assert_array_equal(
      frames[100][60:300, :left, 0] < 230, frames[220][60:300, :left, 0] < 230
    )
    assert np.any(frames[100][60:300, left:] != frames[220][60:300, left:])
