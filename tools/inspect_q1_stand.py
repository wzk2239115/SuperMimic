"""Inspect six recorded Q1 test replays and render them on one clock without running the policy."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from render_q1_lift_pair import _skeleton_tracks
from run_q1_floor_8gpu import XML

from supermimic.recovery_floor import FLOOR_CLASSES
from supermimic.robot import Q1Robot


def test_summary(rows):
  classes = {}
  for name in FLOOR_CLASSES:
    group = [r for r in rows if r["pose_class"] == name]
    if not group:
      continue
    lifts = [
      r["first_supported_lift_step"]
      for r in group
      if r["first_supported_lift_step"] is not None
    ]
    classes[name] = {
      "episodes": len(group),
      "lifted": len(lifts),
      "strict_stand_one_tick": sum(
        r["first_strict_stand_step"] is not None for r in group
      ),
      "stood": sum(r["stand_passed"] for r in group),
      "median_lift_confirmation_s": round(median((i + 4) / 50 for i in lifts), 2)
      if lifts
      else None,
      "median_peak_pelvis_m": round(
        median(r["peak_pelvis_height_m"] for r in group), 3
      ),
    }
  return classes


def inspect_trace(robot, row):
  with np.load(row["trace"], allow_pickle=False) as trace:
    q, contacts = trace["qpos"], trace["floor_contacts"].astype(bool)
    tokens, names = trace["token_ids"], trace["token_names"]
    if (
      int(trace["start_index"]) != row["start_index"]
      or trace["pose_class"].item() != row["pose_class"]
      or trace["asset_sha256"].item() != robot.asset_sha256
      or tuple(trace["robot_joint_names"].tolist()) != robot.joint_names
      or float(trace["fps"]) != 50
      or len(tokens) != row["evaluated_steps"]
      or q.shape != (len(tokens) + 1, robot.model.nq)
      or contacts.shape != (len(q), 3)
    ):
      raise ValueError(f"Trace mismatch: {row['trace']}")
  first = row["first_supported_lift_step"]
  base = {
    "pose_class": row["pose_class"],
    "start_index": row["start_index"],
    "trace": row["trace"],
  }
  if first is None:
    return q, {**base, "lift_confirmed": False}
  # Report steps are one-based. q[step] is the pose AFTER action tokens[step-1].
  start = first + 4
  ticks = np.arange(start, len(q))
  feet_only = contacts[ticks, :2].all(1) & ~contacts[ticks, 2]
  eligible = ticks[feet_only]
  stats = {
    **base,
    "lift_confirmed": True,
    "ticks_since_confirmation": len(ticks),
    "feet_only_contact_ticks": len(eligible),
    "final_pelvis_m": round(float(q[-1, 2]), 3),
    "tokens_since_confirmation": dict(Counter(names[tokens[ticks - 1]].tolist())),
  }
  if len(eligible) == 0:
    return q, stats
  data = mujoco.MjData(robot.model)
  torso = []
  for i in eligible:
    data.qpos[:] = q[i]
    mujoco.mj_kinematics(robot.model, data)
    torso.append(data.xmat[robot.torso_id, 8])
  states = q[eligible].astype(np.float64)
  quat = states[:, 3:7]
  quat /= np.linalg.norm(quat, axis=1, keepdims=True)
  pelvis_up = 1 - 2 * np.sum(quat[:, 1:3] ** 2, axis=1)
  knees = states[
    :, [7 + robot.joint_names.index(f"{s}_knee_joint") for s in ("left", "right")]
  ]
  z = states[:, 2]
  nominal = robot.model.qpos0[2]
  gates = {
    "pelvis_height": (z > 0.40) & (z >= 0.83 * nominal) & (z <= 1.15 * nominal),
    "pelvis_upright": pelvis_up >= 0.94,
    "torso_upright": np.asarray(torso) >= 0.94,
    "left_knee": knees[:, 0] < 0.60,
    "right_knee": knees[:, 1] < 0.60,
  }
  stats.update(
    failed_posture_ticks={k: int((~v).sum()) for k, v in gates.items()},
    posture_pass_ticks=int(np.logical_and.reduce(list(gates.values())).sum()),
    max_pelvis_m_on_feet=round(float(z.max()), 3),
    smallest_worse_knee_rad_on_feet=round(float(knees.max(axis=1).min()), 3),
  )
  return q, stats


def render(robot, clips, destination):
  model = robot.model
  stride = 5
  ticks = np.arange(0, max(len(q) for q in clips.values()), stride).tolist()
  ticks = sorted(set(ticks) | {len(q) - 1 for q in clips.values()})
  xyz = _skeleton_tracks(model, list(clips.values()), ticks)
  width, height = 310, 196
  frames = []
  for k, t in enumerate(ticks):
    im = Image.new("RGB", (3 * width, 2 * height), "#182332")
    draw = ImageDraw.Draw(im)
    for panel, (name, q) in enumerate(clips.items()):
      ox, oy = panel % 3 * width, panel // 3 * height
      pos = xyz[panel, k, : model.nbody]
      # World vertical is fixed; each panel follows horizontal travel.
      xy = pos[:, :2] - pos[robot.root_id, :2]
      # Use the initial root frame to give every example its own side-oblique view.
      w, x, y, z = q[0, 3:7]
      axes = np.array(
        [
          [1 - 2 * (y * y + z * z), 2 * (x * y + w * z)],
          [2 * (x * y - w * z), 1 - 2 * (x * x + z * z)],
        ]
      )
      axis = axes[np.argmax(np.linalg.norm(axes, axis=1))]
      axis = axis / np.linalg.norm(axis)
      side = 0.90 * axis + 0.436 * np.array([-axis[1], axis[0]])
      pts = (
        np.stack(
          [ox + width / 2 + 200 * (xy @ side), oy + height - 14 - 200 * pos[:, 2]],
          axis=1,
        )
        .round()
        .astype(int)
      )
      draw.line(
        (ox, oy + height - 14, ox + width - 1, oy + height - 14), fill="#748698"
      )
      for i, parent in enumerate(model.body_parentid):
        if parent > 0:
          color = "#f4ae72" if model.body(i).name.startswith("right") else "#83ccef"
          draw.line([tuple(pts[parent]), tuple(pts[i])], fill=color, width=3)
      tick = min(t, len(q) - 1)
      draw.text(
        (ox + 6, oy + 5),
        f"{name}   {tick / 50:.2f}s   pelvis {q[tick, 2]:.2f}m",
        fill="white",
      )
    frames.append(im.quantize(colors=64))
  durations = [
    round(1000 * (b - a) / 50) for a, b in zip(ticks[:-1], ticks[1:], strict=True)
  ] + [1200]
  frames[0].save(
    destination,
    save_all=True,
    append_images=frames[1:],
    duration=durations,
    loop=0,
    disposal=2,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run-dir", type=Path, required=True)
  args = parser.parse_args()
  test = json.loads((args.run_dir / "test.json").read_text())
  rows = test["episodes"]
  if not rows or len(rows) != test["evaluated_starts"]:
    raise ValueError("Expected one test report row per episode")
  robot = Q1Robot(XML)
  if robot.asset_sha256 != test["robot_asset_sha256"]:
    raise ValueError("Different Q1 assets from the tested checkpoint")
  clips, details = {}, []
  for label in FLOOR_CLASSES:
    row = next((r for r in rows if r["pose_class"] == label and r.get("trace")), None)
    if row is None:
      continue
    q, detail = inspect_trace(robot, row)
    clips[label] = q
    details.append(detail)
  if not clips:
    raise ValueError("No recorded test trajectories in this report")
  directory = Path(tempfile.mkdtemp(prefix="stand-inspection-", dir=args.run_dir))
  gif = directory / "six-poses.gif"
  render(robot, clips, gif)
  summary = {
    "update": test["update"],
    "test_by_pose": test_summary(rows),
    "recorded_examples": details,
    "gif": str(gif),
  }
  (directory / "inspection.json").write_text(
    json.dumps(summary, indent=2, allow_nan=False) + "\n"
  )
  for row in details:
    label = row["pose_class"]
    group = summary["test_by_pose"][label]
    print(
      f"{label}  抬身 {group['lifted']}/{group['episodes']}  "
      f"骨盆峰值中位数 {group['median_peak_pelvis_m']:.3f} m"
    )
    if row.get("feet_only_contact_ticks", 0):
      print(
        "  回放样本",
        row["start_index"],
        "双脚单独接触地面的帧数",
        row["feet_only_contact_ticks"],
        "其中姿态同时达标",
        row["posture_pass_ticks"],
        "各项未达标帧数",
        json.dumps(row["failed_posture_ticks"]),
      )
  print("完整诊断", directory / "inspection.json")
  notebook_root = Path("/home/jovyan")
  display_path = (
    gif.relative_to(notebook_root) if gif.is_relative_to(notebook_root) else gif
  )
  print("JupyterLab 打开 GIF", display_path)


if __name__ == "__main__":
  main()
