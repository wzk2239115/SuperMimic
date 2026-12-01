"""Inspect live floor loads and planar balance on the CPU Q1 simulator."""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from supermimic.recovery_env import RecoveryEnv

Point2 = tuple[float, float]


@dataclass(frozen=True)
class CrouchSupport:
  """Loads and support geometry measured at the last solved simulation step."""

  foot_normal_n: tuple[float, float]
  foot_contacts: tuple[int, int]
  loaded_foot_contacts: tuple[int, int]
  other_contact_links: tuple[str, ...]
  other_normal_n: float
  com_xyz_m: tuple[float, float, float]
  com_velocity_xyz_mps: tuple[float, float, float]
  support_polygon_xy_m: tuple[Point2, ...]
  support_bounds_xy_m: tuple[Point2, Point2] | None
  foot_pressure_xy_m: Point2 | None
  com_margin_m: float | None
  capture_point_xy_m: Point2 | None
  capture_margin_m: float | None


def _cross(a: Point2, b: Point2, c: Point2) -> float:
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _support_hull(points: list[Point2]) -> tuple[Point2, ...]:
  ordered = sorted(set(points))
  if len(ordered) <= 1:
    return tuple(ordered)
  halves = []
  for candidates in (ordered, reversed(ordered)):
    half: list[Point2] = []
    for point in candidates:
      while len(half) >= 2 and _cross(half[-2], half[-1], point) <= 1e-12:
        half.pop()
      half.append(point)
    halves.append(half)
  return tuple(halves[0][:-1] + halves[1][:-1])


def _signed_margin(point: Point2, hull: tuple[Point2, ...]) -> float | None:
  """Return Euclidean boundary distance, positive only inside the hull."""
  if not hull:
    return None
  if len(hull) == 1:
    return -math.dist(hull[0], point)
  p = np.asarray(point)
  distances = []
  edges = list(zip(hull, (*hull[1:], hull[0]), strict=True))
  for start, end in edges:
    s = np.asarray(start)
    edge = np.asarray(end) - s
    fraction = np.clip(np.dot(p - s, edge) / np.dot(edge, edge), 0.0, 1.0)
    distances.append(float(np.linalg.norm(p - (s + fraction * edge))))
  inside = len(hull) >= 3 and all(_cross(a, b, point) >= 0.0 for a, b in edges)
  return min(distances) if inside else -min(distances)


def _xy(values: np.ndarray) -> Point2:
  return float(values[0]), float(values[1])


def _xyz(values: np.ndarray) -> tuple[float, float, float]:
  return float(values[0]), float(values[1]), float(values[2])


def crouch_support_diagnostics(
  env: RecoveryEnv, world: int = 0, *, min_point_load_n: float = 0.5
) -> CrouchSupport:
  """Inspect one CPU world after a step, without resetting or updating controls.

  The hull uses actual feet-only floor contacts carrying at least
  `min_point_load_n` normal force per point. The extrapolated COM (capture
  point) is a constant-COM-height approximation for level-ground balance.
  Signed margins are negative outside the loaded support hull; a line or
  single contact point has no interior. Non-foot contacts are reported
  separately because they can be temporarily load-bearing.
  """
  if env.device != "cpu":
    raise ValueError("Live contact-force diagnostics require CPU MuJoCo")
  if not 0 <= world < env.num_envs:
    raise IndexError("Q1 world index is outside the simulator")
  if not math.isfinite(min_point_load_n) or min_point_load_n < 0:
    raise ValueError("Minimum contact load must be finite and nonnegative")
  model = env.simulator.cpu_models[world]
  data = env.simulator.cpu_data[world]
  roles = env._geom_roles
  (floor,) = np.flatnonzero(roles == 0)
  plane_normal = data.geom_xmat[floor].reshape(3, 3)[:, 2]
  if not np.allclose(plane_normal, [0.0, 0.0, 1.0]):
    raise ValueError("Support margins require a horizontal floor with upward normal")

  normal = np.zeros(2)
  active_counts = np.zeros(2, dtype=np.int64)
  loaded_counts = np.zeros_like(active_counts)
  points: list[Point2] = []
  weighted_point = np.zeros(2)
  other_links: set[str] = set()
  other_normal = 0.0
  wrench = np.zeros(6)
  for index, contact in enumerate(data.contact):
    if contact.efc_address < 0 or min(contact.geom) < 0:
      continue
    first, second = contact.geom
    if first == floor:
      body_geom = second
    elif second == floor:
      body_geom = first
    else:
      continue
    role = roles[body_geom]
    if role == 0:
      continue
    mujoco.mj_contactForce(model, data, index, wrench)
    load = max(float(wrench[0]), 0.0)
    if role in (1, 2):
      side = role - 1
      active_counts[side] += 1
      normal[side] += load
      weighted_point += load * contact.pos[:2]
      if load > 0.0 and load >= min_point_load_n:
        loaded_counts[side] += 1
        points.append(_xy(contact.pos))
    else:
      other_links.add(model.body(int(model.geom_bodyid[body_geom])).name)
      other_normal += load

  # The contact solver, contact coordinates and derived velocity all belong
  # to the last forward pass, before the final substep integration.
  mujoco.mj_subtreeVel(model, data)
  com = data.subtree_com[env.robot.root_id]
  velocity = data.subtree_linvel[env.robot.root_id]
  com_height = com[2] - data.geom_xpos[floor, 2]
  gravity = -model.opt.gravity[2]
  capture = (
    _xy(com[:2] + velocity[:2] * math.sqrt(com_height / gravity))
    if np.allclose(model.opt.gravity[:2], 0.0) and gravity > 0 and com_height > 0
    else None
  )
  hull = _support_hull(points)
  bounds = (_xy(np.min(hull, axis=0)), _xy(np.max(hull, axis=0))) if hull else None
  foot_pressure = _xy(weighted_point / normal.sum()) if normal.sum() > 0 else None

  return CrouchSupport(
    foot_normal_n=_xy(normal),
    foot_contacts=(int(active_counts[0]), int(active_counts[1])),
    loaded_foot_contacts=(int(loaded_counts[0]), int(loaded_counts[1])),
    other_contact_links=tuple(sorted(other_links)),
    other_normal_n=other_normal,
    com_xyz_m=_xyz(com),
    com_velocity_xyz_mps=_xyz(velocity),
    support_polygon_xy_m=hull,
    support_bounds_xy_m=bounds,
    foot_pressure_xy_m=foot_pressure,
    com_margin_m=_signed_margin(_xy(com), hull),
    capture_point_xy_m=capture,
    capture_margin_m=_signed_margin(capture, hull) if capture is not None else None,
  )
