"""Shape Q1 floor recovery around the physically loaded 10-tick handoff basin."""

import numpy as np
import torch
import warp as wp
from torch import Tensor

from supermimic.recovery_bridge_eval import SupportMeter
from supermimic.recovery_micro_lift import MicroLiftRecoveryEnv

# The Q1 has four sole spheres plus one colliding mesh per foot. If a new
# collision model produces more contacts, fail the hull check for that frame.
MAX_FOOT_CONTACTS = 32
INVALID_MARGIN = -1e6


@wp.kernel
def _collect_support_points(
  geoms: wp.array(dtype=wp.vec2i),
  worlds: wp.array(dtype=int),
  dimensions: wp.array(dtype=int),
  addresses: wp.array2d(dtype=int),
  positions: wp.array(dtype=wp.vec3),
  force: wp.array2d(dtype=float),
  active: wp.array(dtype=int),
  roles: wp.array(dtype=int),
  pyramidal: bool,
  weight: wp.array(dtype=float),
  flags: wp.array2d(dtype=int),
  loads: wp.array2d(dtype=float),
  count: wp.array(dtype=int),
  points: wp.array2d(dtype=wp.vec2),
):
  i = wp.tid()
  if i >= active[0]:
    return
  world = worlds[i]
  address = addresses[i, 0]
  if address < 0 or address >= force.shape[1]:
    return
  a, b = geoms[i][0], geoms[i][1]
  if a < 0 or b < 0:
    return
  role = int(-1)
  if roles[a] == 0:
    role = roles[b]
  elif roles[b] == 0:
    role = roles[a]
  if role < 1:
    return
  wp.atomic_max(flags, world, role - 1, 1)
  if role > 2:
    return
  # On Q1's horizontal plane, the contact normal is vertical. The sum of
  # pyramid-edge forces is its normal component; elliptic cones store it first.
  normal = force[world, address]
  if pyramidal and dimensions[i] > 1:
    end = wp.min(address + 2 * (dimensions[i] - 1), force.shape[1])
    for j in range(address + 1, end):
      normal += force[world, j]
  load = wp.max(normal, 0.0) / weight[world]
  wp.atomic_add(loads, world, role - 1, load)
  if load > 0.001:
    slot = wp.atomic_add(count, world, 1)
    if slot < points.shape[1]:
      points[world, slot] = wp.vec2(positions[i][0], positions[i][1])


@wp.func
def _cross(a: wp.vec2, b: wp.vec2):
  return a[0] * b[1] - a[1] * b[0]


@wp.func
def _hull_margin(points: wp.array2d(dtype=wp.vec2), w: int, n: int, query: wp.vec2):
  # Gift-wrap counterclockwise around the loaded contact points. A line or a
  # singleton has no interior. Repeated coordinates do not become extra edges.
  if n < 3 or n > points.shape[1]:
    return float(INVALID_MARGIN)
  first = int(0)
  for i in range(1, n):
    a, b = points[w, i], points[w, first]
    if a[0] < b[0] or (a[0] == b[0] and a[1] < b[1]):
      first = i
  origin = points[w, first]
  start = origin
  margin = float(1e6)
  for edge_index in range(n):
    edge = wp.vec2(0.0, 0.0)
    next_index = int(first)
    for i in range(n):
      other = points[w, i] - start
      turn = _cross(edge, other)
      if turn < -1.0e-12 or (
        wp.abs(turn) <= 1.0e-12 and wp.length_sq(other) > wp.length_sq(edge)
      ):
        edge = other
        next_index = i
    length = wp.length(edge)
    if length <= 1.0e-8:
      return float(INVALID_MARGIN)
    margin = wp.min(margin, _cross(edge, query - start) / length)
    start = points[w, next_index]
    if start == origin:
      if edge_index < 2:
        return float(INVALID_MARGIN)
      return margin
  return float(INVALID_MARGIN)


@wp.kernel
def _capture_geometry(
  count: wp.array(dtype=int),
  points: wp.array2d(dtype=wp.vec2),
  subtree_com: wp.array2d(dtype=wp.vec3),
  cvel: wp.array2d(dtype=wp.spatial_vector),
  xipos: wp.array2d(dtype=wp.vec3),
  xpos: wp.array2d(dtype=wp.vec3),
  xmat: wp.array2d(dtype=wp.mat33),
  mass_fraction: wp.array2d(dtype=float),
  root: int,
  torso: int,
  left: int,
  right: int,
  gravity: float,
  geometry: wp.array2d(dtype=float),
):
  w = wp.tid()
  com = subtree_com[w, root]
  velocity = wp.vec3(0.0)
  for body in range(1, cvel.shape[1]):
    v = cvel[w, body]
    linear = wp.spatial_bottom(v) + wp.cross(wp.spatial_top(v), xipos[w, body] - com)
    velocity += mass_fraction[w, body] * linear
  estimate = com + velocity * wp.sqrt(wp.max(0.01, com[2]) / gravity)
  point = wp.vec2(estimate[0], estimate[1])
  midpoint = (xpos[w, left] + xpos[w, right]) * 0.5
  geometry[w, 0] = _hull_margin(points, w, count[w], point)
  geometry[w, 1] = wp.length(point - wp.vec2(midpoint[0], midpoint[1]))
  geometry[w, 2] = xmat[w, torso][2, 2]


class BasinRecoveryEnv(MicroLiftRecoveryEnv):
  """Allow hand/torso contact en route; require the loaded contact hull at handoff."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.standing_goal = True  # The collector must allow free contact on the floor.
    self.geometry = torch.zeros((self.num_envs, 3), device=self.device)
    self.score = self.geometry[:, 0].clone()
    self.zero_potential = torch.zeros_like(self.score)
    if self.device.startswith("cuda"):
      self._count = wp.zeros(self.num_envs, dtype=wp.int32, device=self.device)
      self._points = wp.zeros(
        (self.num_envs, MAX_FOOT_CONTACTS), dtype=wp.vec2, device=self.device
      )
    else:
      self.meters = [SupportMeter(self, w) for w in range(self.num_envs)]

  def _active_contacts(self) -> Tensor:
    if self.device == "cpu":
      # Use precisely the saved evaluator's reconstructed state and vertical
      # loads, plus the last solved substep's contact flags used by that gate.
      flags = super()._active_contacts()
      for w, meter in enumerate(self.meters):
        sample = meter.read()
        data = meter.scratch
        com = data.subtree_com[meter.root]
        capture = com[:2] + data.subtree_linvel[meter.root, :2] * np.sqrt(
          max(0.01, com[2]) / meter.gravity
        )
        middle = data.xpos[self.foot_ids, :2].mean(axis=0)
        self.geometry[w] = torch.tensor(
          (
            sample.capture_margin_m
            if sample.capture_margin_m is not None
            else INVALID_MARGIN,
            float(np.linalg.norm(capture - middle)),
            sample.torso_up_cos,
          )
        )
        self.foot_load_bw[w] = torch.tensor(sample.foot_load_bw)
        flags[w, 2] |= bool(sample.other_contacts)
      return flags

    # Read MuJoCo Warp's last solved 2 ms substep on the physics stream.
    # Independent CPU validation re-forwards at the integrated control state.
    data = self.simulator.warp_data
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))):
      self._count.zero_()
      self._warp_contacts.zero_()
      self._warp_foot_load.zero_()
      wp.launch(
        _collect_support_points,
        dim=data.naconmax,
        inputs=[
          data.contact.geom,
          data.contact.worldid,
          data.contact.dim,
          data.contact.efc_address,
          data.contact.pos,
          data.efc.force,
          data.nacon,
          self._warp_geom_roles,
          self._pyramidal,
          wp.from_torch(self.body_weight),
          self._warp_contacts,
          self._warp_foot_load,
          self._count,
          self._points,
        ],
        device=self.device,
      )
      wp.launch(
        _capture_geometry,
        dim=self.num_envs,
        inputs=[
          self._count,
          self._points,
          data.subtree_com,
          data.cvel,
          data.xipos,
          data.xpos,
          data.xmat,
          wp.from_torch(self.mass_fraction),
          self.robot.root_id,
          self.robot.torso_id,
          *self.foot_ids,
          self.gravity,
          wp.from_torch(self.geometry),
        ],
        device=self.device,
      )
    self.foot_load_bw.copy_(wp.to_torch(self._warp_foot_load))
    return wp.to_torch(self._warp_contacts).bool()

  def _stand_potential(self, state: Tensor) -> Tensor:
    # RecoveryEnv retains its actuation costs, success bonus and counters. Its
    # generic upright reward is replaced by progress toward a stable crouch.
    return self.zero_potential

  def _is_standing(self, state: Tensor) -> Tensor:
    margin, distance, torso = self.geometry.unbind(-1)
    height = state[:, 2]
    v, spin = state[:, 29:32].norm(dim=-1), state[:, 32:35].norm(dim=-1)
    joint_speed = state[:, 35:57].abs().amax(dim=-1)
    least = self.foot_load_bw.amin(dim=-1)
    total = self.foot_load_bw.sum(dim=-1)
    feet_only = self.support_contacts[:, :2].all(dim=-1) & ~self.support_contacts[:, 2]
    # Until three loaded contacts exist, steer the capture point toward the
    # ankle midpoint. Only actual measured contact geometry can grant success.
    placement = (1 + (distance / 0.12).square()).reciprocal()
    upright = ((torso + 1) / 1.6).clamp(0, 1)
    load = (least / 0.15).clamp(0, 1) * (total / 0.60).clamp(0, 1)
    hull = torch.sigmoid((margin - 0.005) / 0.018)
    calm = (
      torch.stack((v / 0.18, spin / 0.40, joint_speed / 0.80))
      .amax(0)
      .clamp_min(1)
      .reciprocal()
    )
    height_error = (0.15 - height).clamp_min(0) + (height - 0.37).clamp_min(0)
    height_score = (1 + height_error / 0.08).reciprocal()
    self.score = (
      0.22 * upright
      + 0.23 * placement
      + 0.08 * height_score
      + 0.12 * load
      + 0.10 * feet_only
      + 0.14 * hull * load
      + 0.11 * calm * load * upright
    )
    return (
      feet_only
      & (least >= 0.08)
      & (total >= 0.60)
      & (margin >= 0.005)
      & (height >= 0.15)
      & (height <= 0.37)
      & (torso >= 0.60)
      & (v <= 0.18)
      & (spin <= 0.40)
      & (joint_speed <= 0.80)
    )

  @torch.no_grad()
  def step(self, action: Tensor):
    previous = self.score
    obs, critic, reward, success, timeout = super().step(action)
    # No progress credit across reset, or recurring bonus for sitting still
    # on both feet. Remaining short of the target incurs a small time cost.
    progress = torch.where(self.episode_age > 1, self.score - previous, 0.0)
    reward += 4.0 * progress - 0.02 * (1.0 - self.score)
    return obs, critic, reward, success, timeout
