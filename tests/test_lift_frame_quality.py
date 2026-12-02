"""Measure simultaneous support, posture and motion, irrespective of peak height."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from supermimic.recovery_bridge_eval import Support


def test_physical_lift_frame_quality(tmp_path, monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
  from probe_q1_floor_teacher import lift_frame_quality

  env = SimpleNamespace(
    foot_load_bw=torch.tensor([[0.5, 0.5]]),
    min_height_m=0.28,
    max_height_m=0.32,
  )
  ready = Support(0.30, (0.5, 0.5), (), 0.02, 0.02, 0.02, 0.1, 0.5, 0.95)
  geometry = torch.tensor([0, 0, 0.12, 0.0])

  def quality(s=ready, contact=True, g=geometry):
    return lift_frame_quality(env, s, contact, 0.005, g)

  assert quality() == 1.0
  assert quality(replace(ready, height_m=0.35, foot_load_bw=(1, 0))) == 0
  assert quality(contact=False) == 0
  assert quality(replace(ready, capture_margin_m=None)) == 0
  assert 0 < quality(replace(ready, height_m=0.35)) < 1
  assert 0 < quality(replace(ready, height_m=0.27)) < 1
  assert 0 < quality(replace(ready, torso_up_cos=0.80)) < 1
  assert 0 < quality(g=torch.tensor([0, 0.06, 0.12, 0.0])) < 1
  slow = quality(replace(ready, joint_speed_rad_s=1.2))
  assert 0 < quality(replace(ready, joint_speed_rad_s=2.4)) < slow < 1
