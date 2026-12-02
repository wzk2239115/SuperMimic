from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def test_pairs_include_missed_handoffs_and_preserve_lost_starts(monkeypatch):
  monkeypatch.syspath_prepend(str(TOOLS))
  from check_q1_floor_transfer import paired_counts

  def report(reached):
    return dict(
      first_support_handoff_step=10 if reached >= 1 else None,
      first_micro_lift_step=40 if reached >= 2 else None,
      stand_passed=reached == 3,
    )

  stages = [(3, 0), (0, 1), (2, 3), (0, 0), (1, 2), (0, 0), (0, 0), (0, 0)]
  rows = [
    dict(start_index=i, nominal=report(a), selected=report(b))
    for i, (a, b) in enumerate(stages, 1)
  ]
  result = paired_counts(rows, 8)
  assert result["nominal"] == result["selected"] == dict(support=3, lift=2, stood=1)
  assert result["paired"]["support"] == dict(gained=[2], lost=[1], both=2, neither=4)
  assert result["paired"]["stood"] == dict(gained=[3], lost=[1], both=0, neither=6)
  with pytest.raises(ValueError, match="exactly one pair"):
    paired_counts(rows[:7] + [rows[0]], 8)
  rows[-1]["selected"]["stand_passed"] = True
  with pytest.raises(ValueError, match="handoffs"):
    paired_counts(rows, 8)


def test_only_the_prefix_control_changes_in_paired_replay(tmp_path, monkeypatch):
  monkeypatch.syspath_prepend(str(TOOLS))
  import check_q1_floor_transfer as transfer
  import q1_floor_references
  from probe_q1_floor_teacher import ProbeConfig

  @dataclass(frozen=True)
  class Params:
    gain: float

  cfg = ProbeConfig(
    *(
      tmp_path / k
      for k in ("xml", "starts", "demo", "micro", "deep_bank", "deep", "trace")
    )
  )
  floor_params, lift_params = Params(0.3), Params(0.8)
  alternate = tmp_path / "alternate"
  prefix = object()
  calls = []
  monkeypatch.setattr(transfer, "nominal_prefix", lambda *args: prefix)
  monkeypatch.setattr(q1_floor_references, "choose_floor_demo", lambda *args: alternate)

  def verify(cfg2, index, kind, prefixes, **options):
    assert index == 6 and prefixes == [prefix]
    assert cfg2.demo == cfg.demo and cfg2.starts == cfg.starts
    assert options["feedback_params"] is lift_params
    cfg2.trace_dir.mkdir()
    pose = cfg2.trace_dir / "pose.npz"
    np.savez(pose, qpos=np.arange(29)[None, :])
    calls.append(options)
    return [
      {
        "pose_trace": str(pose),
        "prefix_length": 92 if "floor_params" in options else 212,
        "floor_action_budget": 212,
        "feedback_params": {"gain": 0.8},
      }
    ]

  monkeypatch.setattr(transfer, "verify_start", verify)
  result = transfer.replay_floor_pair(
    cfg, 6, lift_params, floor_params, alternate, "nearest", 50
  )
  assert result["selected_floor_demo"] == str(alternate)
  assert "floor_params" not in calls[0] and "floor_demo" not in calls[0]
  assert (
    calls[1]["floor_params"] is floor_params and calls[1]["floor_demo"] == alternate
  )
