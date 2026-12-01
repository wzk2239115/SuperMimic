"""Cross-check the batched support-hull kernels with CPU MuJoCo geometry."""

import numpy as np
import torch
import warp as wp

from supermimic.recovery_basin import (
  INVALID_MARGIN,
  BasinRecoveryEnv,
  _capture_geometry,
  _collect_support_points,
)
from supermimic.recovery_bridge_eval import support_margin


def test_warp_capture_geometry_matches_contact_hulls():
  square = [(-0.04, -0.03), (0.04, 0.03), (-0.04, 0.03), (0.04, -0.03)]
  clouds = [
    [],
    square[:1],
    [(-0.1, 0), (0.1, 0), (0, 0)],
    square,
    square,
    square + square[:1],
  ]
  count = len(clouds)
  all_points = np.zeros((count, 8, 2), dtype=np.float32)
  mass = np.tile([0.0, 0.6, 0.4], (count, 1)).astype(np.float32)
  com = np.zeros((count, 3, 3), dtype=np.float32)
  com[:, 1, 2] = 0.26
  com[4, 1, 0] = 0.1
  pos = com.copy()
  pos[:, 2, 1] += 0.05
  vel = np.zeros((count, 3, 6), dtype=np.float32)
  vel[:, 2, 2] = 0.9
  vel[:, 2, 3] = 0.08
  for i, cloud in enumerate(clouds):
    if cloud:
      all_points[i, : len(cloud)] = cloud
  out = wp.zeros((count, 3), dtype=float, device="cpu")
  gravity = 9.81
  args = [
    wp.array([len(c) for c in clouds], dtype=int, device="cpu"),
    wp.array(all_points, dtype=wp.vec2, device="cpu"),
    wp.array(com, dtype=wp.vec3, device="cpu"),
    wp.array(vel, dtype=wp.spatial_vector, device="cpu"),
    wp.array(pos, dtype=wp.vec3, device="cpu"),
    wp.array(pos, dtype=wp.vec3, device="cpu"),
    wp.array(np.tile(np.eye(3), (count, 3, 1, 1)), dtype=wp.mat33, device="cpu"),
    wp.array(mass, dtype=float, device="cpu"),
    1,
    2,
    1,
    2,
    gravity,
    out,
  ]
  wp.launch(_capture_geometry, count, inputs=args, device="cpu")
  for i, cloud in enumerate(clouds):
    center = com[i, 1]
    speed = (
      mass[i, :, None] * (vel[i, :, 3:] + np.cross(vel[i, :, :3], pos[i] - center))
    ).sum(axis=0)
    point = center[:2] + speed[:2] * np.sqrt(center[2] / gravity)
    ref = support_margin(np.array(cloud).reshape(-1, 2), point)
    np.testing.assert_allclose(
      out.numpy()[i, 0], ref if ref is not None else INVALID_MARGIN, atol=1e-6
    )


def test_warp_point_collection_uses_positive_load_and_excludes_other_links():
  def arr(values, dtype):
    return wp.array(values, dtype=dtype, device="cpu")

  flags = wp.zeros((1, 3), dtype=int, device="cpu")
  loads = wp.zeros((1, 2), dtype=float, device="cpu")
  count = wp.zeros(1, dtype=int, device="cpu")
  points = wp.zeros((1, 8), dtype=wp.vec2, device="cpu")
  wp.launch(
    _collect_support_points,
    dim=5,
    inputs=[
      arr([(0, 1), (2, 0), (0, 3), (0, 2), (0, 1)], wp.vec2i),
      arr([0] * 5, int),
      arr([3, 1, 1, 1, 1], int),
      arr([[0], [4], [5], [6], [-1]], int),
      arr([(i, 0, 0) for i in range(5)], wp.vec3),
      arr([[5.0, 10.0, 15.0, 20.0, 25.0, 12.0, 0.05]], float),
      arr([5], int),
      arr([0, 1, 2, 3], int),
      True,
      arr([100.0], float),
      flags,
      loads,
      count,
      points,
    ],
    device="cpu",
  )
  np.testing.assert_array_equal(flags.numpy(), [[1, 1, 1]])
  np.testing.assert_allclose(loads.numpy(), [[0.5, 0.2505]], atol=1e-6)
  assert count.numpy().tolist() == [2]
  assert set(points.numpy()[0, :2, 0].tolist()) == {0.0, 1.0}


def test_basin_gate_requires_measured_margin_calm_joints_and_torso():
  from types import SimpleNamespace

  env = SimpleNamespace(
    geometry=torch.tensor([[0.01, 0.03, 0.9]] * 5),
    foot_load_bw=torch.full((5, 2), 0.5),
    support_contacts=torch.tensor([[True, True, False]] * 5),
  )
  state = torch.zeros(5, 57)
  state[:, 2] = 0.23
  env.geometry[1, 0] = INVALID_MARGIN
  env.geometry[2, 2] = 0.55
  state[3, 39] = 0.9
  env.support_contacts[4, 2] = True
  assert BasinRecoveryEnv._is_standing(env, state).tolist() == [
    True,
    False,
    False,
    False,
    False,
  ]
