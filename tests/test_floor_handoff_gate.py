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


def test_margin_diagnostics_separate_missing_hull_outside_and_gate_threshold():
  cfg = SimpleNamespace(basin_steps=10, capture_margin_m=0.005)
  attempt = Attempt(cfg, None, None, None, None, 15, 400, None, None)
  flags = np.array([True, True, False])
  good = Support(0.2, (0.5, 0.5), (), 0.02, 0.02, 0.01, 0.02, 0.1, 0.9)
  for step, margin in enumerate((None, -0.003, 0.002, 0.007), 1):
    attempt.observe(step, flags, replace(good, capture_margin_m=margin))
  report = attempt.report()
  assert report["loaded_missing_hull_steps"] == 1
  assert report["loaded_defined_margin_steps"] == 3
  assert report["loaded_positive_margin_steps"] == 2
  assert report["loaded_margin_pass_steps"] == 1
  assert report["max_loaded_capture_margin_m"] == 0.007
  assert report["longest_basin_steps"] == 1


def test_specialist_full_chain_uses_original_floor_horizon():
  from supermimic.recovery_fall_eval import evaluation_horizon

  floor = {"goal": "floor_recovery", "episode_steps": 1800}
  prefix = {
    "goal": "support_handoff",
    "episode_steps": 400,
    "source_episode_steps": 1800,
  }
  cfg = SimpleNamespace(episode_steps=None)
  assert evaluation_horizon(cfg, floor) == evaluation_horizon(cfg, prefix) == 1800
  with pytest.raises(ValueError, match="1800"):
    evaluation_horizon(SimpleNamespace(episode_steps=400), prefix)
