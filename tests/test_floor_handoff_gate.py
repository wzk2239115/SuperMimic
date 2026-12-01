"""Check causal handoff dwell and its diagnostics on measured support samples."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from supermimic.recovery_bridge_eval import Support
from supermimic.recovery_floor_handoff import Attempt


def test_handoff_requires_uninterrupted_bilateral_loaded_basin():
  cfg = SimpleNamespace(basin_steps=3, capture_margin_m=0.005)
  attempt = Attempt(cfg, None, None, None, None, 15, 400, None, None)
  flags = np.array([True, True, False])
  good = Support(0.19, (0.5, 0.5), (), 0.02, 0.02, 0.01, 0.02, 0.1, 0.9)
  unstable = replace(good, capture_margin_m=-0.01, root_spin_rad_s=0.42)
  unloaded = replace(good, foot_load_bw=(0.08, 0.0))
  for step, sample in enumerate((good, good, unstable, unloaded, good, good, good), 1):
    attempt.observe(step, flags, sample)
    assert attempt.phase == ("micro" if step == 7 else "floor")
  report = attempt.report()
  assert report["controller_phase_steps"] == {"floor": 7}
  assert report["first_support_handoff_step"] == 7
  assert report["loaded_bilateral_prefix_steps"] == 6
  assert report["gate_failure_steps"] == {"capture_margin": 1, "root_angular_speed": 1}
  assert report["prefix_contact_failure_steps"] == {"insufficient_foot_load": 1}


@pytest.mark.parametrize("field", ("height_m", "capture_margin_m", "joint_speed_rad_s"))
def test_nonfinite_measurements_do_not_trigger_handoff(field):
  good = Support(0.19, (0.5, 0.5), (), 0.02, 0.02, 0.01, 0.02, 0.1, 0.9)
  assert not replace(good, **{field: float("nan")}).in_basin(0.005)
