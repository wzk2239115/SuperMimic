"""Render two continuous Q1 trials on the same clock and world-space scale."""

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _skeleton_tracks(model, poses, ticks):
  data = mujoco.MjData(model)
  feet = []
  # Draw the four sole markers in perimeter order, including the toe and heel.
  for side in ("left", "right"):
    body = model.body(f"{side}_ankle_roll_link").id
    geoms = np.flatnonzero(
      (model.geom_bodyid == body) & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
    )
    xy = model.geom_pos[geoms, :2]
    if len(xy) != 4:
      raise ValueError("Expected four Q1 sole markers on each ankle")
    rel = xy - xy.mean(axis=0)
    feet.extend(geoms[np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))])
  tracks = []
  for track in poses:
    positions = []
    for tick in ticks:
      data.qpos[:] = track[min(tick, len(track) - 1)]
      mujoco.mj_kinematics(model, data)
      positions.append(np.vstack((data.xpos, data.geom_xpos[feet])))
    tracks.append(np.stack(positions))

  return np.stack(tracks)


def render_lift_pair(
  xml: Path,
  control: dict,
  trial: dict,
  output: Path,
  *,
  labels=("Baseline", "Lift variant"),
  details=None,
) -> None:
  model = mujoco.MjModel.from_xml_path(str(xml))
  rows = [control, trial]
  if control["start_index"] != trial["start_index"]:
    raise ValueError("Compare two controllers on the same physical start")
  poses = []
  for row in rows:
    with np.load(row["pose_trace"], allow_pickle=False) as trace:
      qpos = trace["qpos"]
      if float(trace["fps"]) != 50 or qpos.shape != (
        row["evaluated_steps"] + 1,
        model.nq,
      ):
        raise ValueError("Expected the initial Q1 pose and one pose per 50 Hz action")
      if not np.isfinite(qpos).all():
        raise ValueError("Nonfinite Q1 poses cannot be drawn")
      poses.append(qpos)
  if not np.array_equal(poses[0][0], poses[1][0]):
    raise ValueError("Paired trajectories must begin at the same pose")

  last = [len(track) - 1 for track in poses]
  ticks = set(range(0, max(last) + 1, 4)) | set(last)
  for row in rows:
    for key in ("first_support_handoff_step", "first_micro_lift_step"):
      if row[key] is not None:
        ticks.add(int(row[key]))
  ticks = sorted(ticks)

  xyz = _skeleton_tracks(model, poses, ticks)
  # A fixed side-oblique view keeps height literal and slipping visible. The
  # initial head-to-heel direction aligns the view across arbitrary floor yaw.
  head = model.body("head_link").id
  axis = xyz[0, 0, head, :2] - xyz[0, 0, -8:, :2].mean(axis=0)
  if np.linalg.norm(axis) < 1e-5:
    axis = np.array([1.0, 0.0])
  axis = axis / np.linalg.norm(axis)
  axis = np.array([0.94 * axis[0] - 0.34 * axis[1], 0.34 * axis[0] + 0.94 * axis[1]])
  axis /= np.linalg.norm(axis)
  depth_axis = np.array([-axis[1], axis[0]])
  horizontal = xyz[..., :2] @ axis
  depth = xyz[..., :2] @ depth_axis
  z = xyz[..., 2]
  left, right = horizontal[..., 1:].min(), horizontal[..., 1:].max()
  panel, height, ground = 410, 366, 300
  scale = min(
    (panel - 58) / max(right - left, 0.42), (ground - 85) / max(z[..., 1:].max(), 0.77)
  )
  xy = (
    np.stack(
      (panel / 2 + (horizontal - (left + right) / 2) * scale, ground - z * scale),
      axis=-1,
    )
    .round()
    .astype(int)
  )

  colors = {"left": "#5797df", "right": "#df9558", "center": "#4d5866"}
  edges = []
  for b in range(1, model.nbody):
    name = model.body(b).name
    side = name.split("_")[0]
    parent = model.body_parentid[b]
    if parent > 0:
      edges.append(
        (parent, b, colors.get(side, colors["center"]), 8 if side not in colors else 5)
      )
  for i, side in enumerate(("left", "right")):
    start = model.nbody + i * 4
    for c in range(4):
      edges.append((start + c, start + (c + 1) % 4, colors[side], 4))
    edges.append((model.body(f"{side}_ankle_roll_link").id, start, colors[side], 4))

  title = ImageFont.load_default(size=19)
  label = ImageFont.load_default(size=15)
  detail = ImageFont.load_default(size=13)
  frames = []
  for j, tick in enumerate(ticks):
    frame = Image.new("RGB", (2 * panel, height), "#f8fafc")
    draw = ImageDraw.Draw(frame)
    for i, (row, name) in enumerate(zip(rows, labels, strict=True)):
      offset = i * panel
      now = min(last[i], tick)
      draw.text((offset + 16, 11), name, font=title, fill="#19283a")
      draw.text(
        (offset + 16, 39),
        details[i]
        if details is not None
        else str(row["micro_variant"]).replace("_", " "),
        font=detail,
        fill="#496071",
      )
      draw.text(
        (offset + panel - 16, 14),
        f"{now / 50:.2f} s",
        anchor="rt",
        font=label,
        fill="#344c5c",
      )
      draw.line(
        (offset + 13, ground, offset + panel - 13, ground), fill="#afbdc9", width=2
      )
      points = xy[i, j] + [offset, 0]
      for a, b, color, width in sorted(
        edges, key=lambda edge: depth[i, j, [edge[0], edge[1]]].mean()
      ):
        p, q = tuple(points[a]), tuple(points[b])
        draw.line((p, q), fill=color, width=width)
        x, y = q
        draw.ellipse(
          (x - width // 2, y - width // 2, x + width // 2, y + width // 2), fill=color
        )
      x, y = points[head]
      r = max(4, int(scale * 0.035))
      draw.ellipse((x - r, y - r, x + r, y + r), fill=colors["center"])
      phase = "Floor to support"
      if (
        row["first_support_handoff_step"] is not None
        and now >= row["first_support_handoff_step"]
      ):
        phase = "Lift"
      if (
        row["first_micro_lift_step"] is not None and now >= row["first_micro_lift_step"]
      ):
        phase = "Stand"
      terminal = now == last[i]
      if terminal:
        phase = "Stood for 2 s" if row["stand_passed"] else "Stopped"
      draw.text(
        (offset + 16, 310),
        phase,
        font=label,
        fill="#194b38" if terminal and row["stand_passed"] else "#273847",
      )
      if terminal and row["failure"]:
        draw.text(
          (offset + 16, 337),
          row["failure"].replace("_", " "),
          font=detail,
          fill="#804538",
        )
      else:
        draw.text((offset + 16, 337), "Left", font=detail, fill=colors["left"])
        draw.text((offset + 51, 337), "Right", font=detail, fill=colors["right"])
    draw.line((panel, 0, panel, height), fill="#c7d1dc", width=1)
    frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
  durations = [(b - a) * 20 for a, b in zip(ticks[:-1], ticks[1:], strict=True)] + [900]
  with output.open("xb") as stream:
    frames[0].save(
      stream,
      format="GIF",
      save_all=True,
      append_images=frames[1:],
      duration=durations,
      loop=0,
    )
