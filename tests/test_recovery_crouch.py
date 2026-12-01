"""The crouch handoff distinguishes support from merely raising the pelvis."""

from pathlib import Path

import numpy as np
import torch

from supermimic.recovery_crouch import CrouchRecoveryEnv, supported_crouch
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot


def test_crouch_gate_requires_support_bent_knees_and_low_speed():
  xml = Path(__file__).resolve().parents[1] / "assets/q1_v3/xml/q1_v3_mc.xml"
  robot = Q1Robot(xml)
  state = torch.zeros(6, robot.state_dim)
  state[:, 2:4] = torch.tensor([0.38, 1.0])
  knees = [
    7 + robot.joint_names.index(f"{side}_knee_joint") for side in ("left", "right")
  ]
  state[:, knees] = 1.18
  state[1, 2] = 0.18
  state[2, knees] = 0.2
  state[3, 32] = 0.5
  starts = RecoveryStarts(state, ("crouched",), torch.zeros(6, dtype=torch.long))
  env = CrouchRecoveryEnv(robot, starts, 6, "cpu")
  env.support_contacts[:, :2] = True
  env.support_contacts[4, 2] = True
  env.support_contacts[5, 0] = False

  assert supported_crouch(env, state).tolist() == [
    True,
    False,
    False,
    False,
    False,
    False,
  ]
  potential = env._stand_potential(state)
  assert potential[0] > potential[1]
  assert potential[0] > potential[2]


def test_captured_reset_retains_control_target_and_depth(tmp_path: Path):
  xml = Path(__file__).resolve().parents[1] / "assets/q1_v3/xml/q1_v3_mc.xml"
  robot = Q1Robot(xml)
  filename = tmp_path / "starts.npz"
  targets = np.repeat(robot.model.qpos0[None, 7:], 2, axis=0)
  elbow = robot.joint_names.index("left_elbow_joint")
  targets[:, elbow] = (0.2, 0.3)
  np.savez(
    filename,
    qpos=np.repeat(robot.model.qpos0[None], 2, axis=0),
    qvel=np.zeros((2, 28)),
    joint_target_rad=targets,
    depth_band_m=np.array([0.20, 0.24]),
    pose_class=np.array(["low_support", "low_support"]),
    robot_joint_names=np.asarray(robot.joint_names),
    robot_name="q1_v3",
    root_quat_order="wxyz",
    asset_sha256=robot.asset_sha256,
  )
  starts = RecoveryStarts.load(filename, robot, "cpu")
  env = CrouchRecoveryEnv(robot, starts, 2, "cpu", balance_weight=0.30)
  reversed_ids = torch.tensor([1, 0])
  env.reset(torch.arange(2), reversed_ids)
  torch.testing.assert_close(starts.depth_bands_m, torch.tensor([0.20, 0.24]))
  restored = robot.default_q + env.simulator.action_scale * env.simulator.last_action
  torch.testing.assert_close(restored, torch.from_numpy(targets).float()[reversed_ids])
  assert torch.isfinite(env._stand_potential(env.simulator.state())).all()
