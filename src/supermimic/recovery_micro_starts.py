"""Capture a stable low-crouch window from an exact Q1 CPU replay."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from supermimic.recovery_bridge_eval import Support, SupportMeter, load_candidates
from supermimic.recovery_env import RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot


@dataclass
class Config:
  robot_xml: Path
  starts: Path
  candidate: Path
  output_dir: Path
  candidate_row: int = 0
  min_window_steps: int = 10
  split_gap_steps: int = 5
  capture_margin_m: float = 0.005
  cpu_threads: int = 2


@dataclass(frozen=True)
class Frame:
  step: int
  qpos: np.ndarray
  qvel: np.ndarray
  target: np.ndarray
  support: Support


def inventory(frames: list[Frame]) -> dict:
  return {
    "count": len(frames),
    "first_step": frames[0].step,
    "last_step": frames[-1].step,
    "min_height_m": min(frame.support.height_m for frame in frames),
    "max_height_m": max(frame.support.height_m for frame in frames),
    "min_capture_margin_m": min(frame.support.capture_margin_m for frame in frames),
    "min_single_foot_load_bw": min(min(frame.support.foot_load_bw) for frame in frames),
  }


def capture(cfg: Config) -> dict:
  if min(cfg.min_window_steps, cfg.split_gap_steps, cfg.cpu_threads) < 1:
    raise ValueError("The minimum window, split gap and CPU threads must be positive")
  if not np.isfinite(cfg.capture_margin_m) or cfg.capture_margin_m < 0:
    raise ValueError("Capture margin must be finite and nonnegative")
  outputs = tuple(
    cfg.output_dir / name for name in ("train.npz", "heldout.npz", "summary.json")
  )
  for path in outputs:
    if path.exists():
      raise FileExistsError(path)

  torch.set_num_threads(cfg.cpu_threads)
  robot = Q1Robot(cfg.robot_xml).to("cpu")
  starts = RecoveryStarts.load(cfg.starts, robot, "cpu")
  candidates = load_candidates((cfg.candidate,), starts, robot)
  candidate = next((row for row in candidates if row.row == cfg.candidate_row), None)
  if candidate is None:
    raise ValueError(
      f"{cfg.candidate}: candidate row {cfg.candidate_row} does not exist"
    )
  env = RecoveryEnv(
    robot, starts, 1, "cpu", episode_steps=max(500, len(candidate.actions))
  )
  env.reset(torch.zeros(1, dtype=torch.long), torch.tensor([candidate.start_index]))
  meter = SupportMeter(env)
  sim = env.simulator
  zero = robot.default_q + sim.context[:, robot.context_layout.motor_offset]
  current: list[Frame] = []
  longest: list[Frame] = []
  for step, latent in enumerate(candidate.actions, start=1):
    env.step(latent[None])
    support = meter.read()
    if not support.in_basin(cfg.capture_margin_m):
      if len(current) > len(longest):
        longest = current
      current = []
      continue
    target = (zero + sim.action_scale * sim.last_action)[0].numpy().copy()
    current.append(
      Frame(step, meter.live.qpos.copy(), meter.live.qvel.copy(), target, support)
    )
  if len(current) > len(longest):
    longest = current

  required = max(cfg.min_window_steps, cfg.split_gap_steps + 4)
  if len(longest) < required:
    raise ValueError(
      f"Longest stable window was {len(longest)} ticks; need {required} at 50 Hz "
      f"for two training states, two held-out states and the {cfg.split_gap_steps}-tick gap"
    )
  usable = len(longest) - cfg.split_gap_steps
  split = min(usable - 2, (2 * usable + 1) // 3)
  train = longest[:split]
  heldout = longest[split + cfg.split_gap_steps :]
  start_class = starts.labels[int(starts.class_ids[candidate.start_index])]
  source = {
    "source_starts": str(cfg.starts.resolve()),
    "source_candidate": str(cfg.candidate.resolve()),
    "source_candidate_row": cfg.candidate_row,
    "source_start_index": candidate.start_index,
    "source_start_class": start_class,
    "fps": 50,
  }
  cfg.output_dir.mkdir(parents=True, exist_ok=True)
  for path, frames in zip(outputs[:2], (train, heldout), strict=True):
    with path.open("xb") as stream:
      np.savez_compressed(
        stream,
        qpos=np.stack([frame.qpos for frame in frames]),
        qvel=np.stack([frame.qvel for frame in frames]),
        joint_target_rad=np.stack([frame.target for frame in frames]),
        pose_class=np.full(len(frames), "micro_crouch"),
        robot_name="q1_v3",
        root_quat_order="wxyz",
        robot_joint_names=np.asarray(robot.joint_names),
        asset_sha256=robot.asset_sha256,
        source_steps=np.asarray([frame.step for frame in frames]),
        capture_margin_m=np.asarray(
          [frame.support.capture_margin_m for frame in frames]
        ),
        foot_load_bw=np.asarray([frame.support.foot_load_bw for frame in frames]),
        **source,
      )
  report = {
    **source,
    "original_prefix_steps": len(candidate.actions),
    "required_window_steps": required,
    "split_gap_steps": cfg.split_gap_steps,
    "required_capture_margin_m": cfg.capture_margin_m,
    "stable_window": inventory(longest),
    "train": {"path": str(outputs[0]), **inventory(train)},
    "heldout": {"path": str(outputs[1]), **inventory(heldout)},
  }
  with outputs[2].open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2, allow_nan=False)
    stream.write("\n")
  return report


def main() -> None:
  print(json.dumps(capture(tyro.cli(Config)), allow_nan=False), flush=True)


if __name__ == "__main__":
  main()
