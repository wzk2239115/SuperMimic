"""Mine training-only Q1 support approaches from physical rollouts of the floor actor."""

import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from supermimic.recovery_bridge_eval import Support, SupportMeter
from supermimic.recovery_deep_distill import digest
from supermimic.recovery_floor import FLOOR_CLASSES, FloorRecoveryEnv
from supermimic.recovery_micro_eval import current_target
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_token_actor import load_demonstration
from supermimic.recovery_train import checkpoint_on, policy_from_checkpoint
from supermimic.robot import Q1Robot

SAMPLE_SEED = 68941
MAX_STEPS = 600


@dataclass
class Snapshot:
  row: int
  step: int
  label: str
  qpos: np.ndarray
  qvel: np.ndarray
  target: np.ndarray


def contact_stage(support: Support) -> int:
  left, right = support.foot_load_bw
  if min(left, right) >= 0.08 and support.loaded:
    return 2 if not support.other_contacts else 1
  return 0 if max(left, right) >= 0.08 else -1


def distinct(a: Snapshot, b: Snapshot) -> bool:
  if abs(a.step - b.step) < 10:
    return False
  return bool(
    np.linalg.norm(a.qpos[:3] - b.qpos[:3]) > 0.025
    or abs(a.qpos[3:7] @ b.qpos[3:7]) < 0.998
    or np.abs(a.qpos[7:] - b.qpos[7:]).max() > 0.12
  )


@torch.inference_mode()
def collect(
  bank: Path, xml: Path, checkpoint: Path, rows: list[int]
) -> tuple[list[Snapshot], list[int]]:
  torch.set_num_threads(1)
  robot = Q1Robot(xml)
  starts = RecoveryStarts.load(bank, robot, "cpu")
  parent = checkpoint_on(checkpoint, robot, "cpu")
  horizon = int(parent["episode_steps"])
  env = FloorRecoveryEnv(robot, starts, 1, "cpu", horizon, int(parent["stand_steps"]))
  policy = policy_from_checkpoint(parent, env, "cpu")
  meter = SupportMeter(env)
  ids = torch.zeros(1, dtype=torch.long)
  result, invalid = [], []
  for row in rows:
    obs, _ = env.reset(ids, torch.tensor([row]))
    label = starts.labels[int(starts.class_ids[row])]
    initial = Snapshot(
      row,
      0,
      label,
      meter.live.qpos.copy(),
      meter.live.qvel.copy(),
      current_target(env).numpy().copy(),
    )
    best: dict[int, tuple[tuple, Snapshot]] = {}
    ready_run = 0
    for tick in range(1, min(MAX_STEPS, horizon) + 1):
      action = policy.deterministic(obs)
      before = meter.live.time
      if not torch.isfinite(action).all():
        invalid.append(row)
        break
      try:
        obs, _, _, _, _ = env.step(action)
      except FloatingPointError:
        invalid.append(row)
        break
      if abs(meter.live.time - before - 0.02) > 1e-7 or meter.live.warning.number.any():
        invalid.append(row)
        break
      flags = env.support_contacts[0]
      if not flags[:2].any():
        ready_run = 0
        continue
      support = meter.read()
      loaded_feet_only = bool(flags[:2].all() and not flags[2])
      eligible = loaded_feet_only and support.in_basin(0.005)
      ready_run = ready_run + 1 if eligible else 0
      if ready_run == 10:
        break
      stage = contact_stage(support)
      if eligible or stage < 0:
        continue
      # Within each contact stage, keep the pre-handoff state closest to
      # satisfying the physical subgates. This retrospective choice is used
      # solely to seed training resets, never to switch a running policy.
      failing = sum(support.basin_failures(0.005).values())
      key = (
        -failing,
        support.torso_up_cos,
        support.capture_margin_m if support.capture_margin_m is not None else -np.inf,
        -support.joint_speed_rad_s,
      )
      if stage not in best or key > best[stage][0]:
        snapshot = Snapshot(
          row,
          tick,
          f"approach_{label}",
          meter.live.qpos.copy(),
          meter.live.qvel.copy(),
          current_target(env).numpy().copy(),
        )
        if distinct(snapshot, initial):
          best[stage] = key, snapshot
    if row in invalid:
      continue
    chosen: list[Snapshot] = []
    for stage in sorted(best, reverse=True):
      sample = best[stage][1]
      if all(distinct(sample, other) for other in chosen):
        chosen.append(sample)
    result.extend(sorted(chosen, key=lambda sample: sample.step))
  return result, invalid


def prepare(
  run: Path,
  checkpoint: Path,
  demonstration: Path,
  xml: Path,
  output: Path,
  workers: int = 6,
  per_class: int = 4,
) -> dict:
  if min(workers, per_class) < 1:
    raise ValueError("Positive worker and per-class counts are required")
  if output.exists():
    raise FileExistsError(output)
  bank = run / "train.npz"
  robot = Q1Robot(xml)
  starts = RecoveryStarts.load(bank, robot, "cpu")
  payload = checkpoint_on(checkpoint, robot, "cpu")
  if payload.get("goal") != "floor_recovery" or payload["starts_sha256"] != digest(
    bank
  ):
    raise ValueError("The source policy must be trained on this run's train.npz")
  demo = load_demonstration(demonstration, robot, "cpu")
  if demo.sha256 != payload.get("demonstration_sha256"):
    raise ValueError("Use the demonstration from the floor checkpoint")
  rng = np.random.default_rng(SAMPLE_SEED)
  selected = []
  for label in FLOOR_CLASSES:
    indices = starts.pool((label,)).numpy()
    selected.extend(
      rng.choice(indices, min(per_class, len(indices)), replace=False).tolist()
    )
  workers = min(workers, len(selected))
  snapshots: list[Snapshot] = []
  invalid: list[int] = []
  if workers == 1:
    snapshots, invalid = collect(bank, xml, checkpoint, selected)
  else:
    with ProcessPoolExecutor(
      workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
      futures = [
        pool.submit(collect, bank, xml, checkpoint, selected[i::workers])
        for i in range(workers)
      ]
      for future in futures:
        found, failed = future.result()
        snapshots.extend(found)
        invalid.extend(failed)
  snapshots.sort(key=lambda s: (s.row, s.step))
  fields = ("qpos", "qvel", "joint_target_rad", "pose_class")
  meta = ("robot_name", "root_quat_order", "robot_joint_names", "asset_sha256")
  with np.load(bank, allow_pickle=False) as original:
    floor_rows = np.flatnonzero(np.isin(original["pose_class"], FLOOR_CLASSES))
    arrays = {k: [original[k][floor_rows]] for k in fields if k in original}
    if "joint_target_rad" not in arrays:
      arrays["joint_target_rad"] = [arrays["qpos"][0][:, 7:].copy()]
    metadata = {k: original[k] for k in meta}
  with np.load(demonstration, allow_pickle=False) as teacher:
    phases = np.flatnonzero(teacher["phase_ids"] == 0)
    # Last 10 prefix controls may already have been collecting the handoff dwell.
    early = phases[:-10:4]
    if len(early):
      for k in fields[:-1]:
        arrays[k].append(teacher[k][early])
      arrays["pose_class"].append(np.full(len(early), "demo_prefix"))
  if snapshots:
    arrays["qpos"].append(np.stack([s.qpos for s in snapshots]))
    arrays["qvel"].append(np.stack([s.qvel for s in snapshots]))
    arrays["joint_target_rad"].append(np.stack([s.target for s in snapshots]))
    arrays["pose_class"].append(np.array([s.label for s in snapshots]))
  merged = {k: np.concatenate(parts) for k, parts in arrays.items()}
  source_rows = np.r_[
    floor_rows,
    np.full(len(early), -1, dtype=np.int64),
    np.asarray([s.row for s in snapshots], dtype=np.int64),
  ]
  source_steps = np.r_[
    np.zeros(len(floor_rows), dtype=np.int64),
    early,
    np.asarray([s.step for s in snapshots], dtype=np.int64),
  ]
  parent_digest = digest(checkpoint)
  output.parent.mkdir(parents=True, exist_ok=True)
  with output.open("xb") as stream:
    np.savez_compressed(
      stream,
      **metadata,
      **merged,
      source_train_row=source_rows,
      source_step=source_steps,
      source_checkpoint_sha256=parent_digest,
      source_train_sha256=payload["starts_sha256"],
      demonstration_sha256=demo.sha256,
    )
  return {
    "source_update": payload["update"],
    "source_checkpoint_sha256": parent_digest,
    "sample_seed": SAMPLE_SEED,
    "rollout_steps_limit": min(MAX_STEPS, int(payload["episode_steps"])),
    "sampled_floor_train_rows": selected,
    "invalid_rollout_rows": sorted(invalid),
    "floor_starts": len(floor_rows),
    "demo_prefix_starts": len(early),
    "approach_starts": len(snapshots),
    "counts_by_label": dict(Counter(merged["pose_class"].tolist())),
  }
