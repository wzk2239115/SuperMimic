"""Check the search archive against an independent native MuJoCo replay."""

from pathlib import Path

import numpy as np
import torch

from supermimic import recovery_prefix_search as searcher
from supermimic.recovery_bridge_eval import SupportMeter
from supermimic.recovery_deep_distill import digest
from supermimic.recovery_env import TARGET_STEP_RAD, RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot

XML = Path(__file__).resolve().parents[1] / "assets/q1_v3/xml/q1_v3_mc.xml"


def test_prefix_targets_use_the_next_pre_action_setpoint(tmp_path):
  robot = Q1Robot(XML)
  # Deliberately distinct synthetic samples exercise phase alignment only.
  command = np.zeros((4, robot.model.nu), dtype=np.float32)
  command[:, 0] = [0.01, 0.02, 0.03, 0.04]
  latent = command * 10
  demo = tmp_path / "format_fixture.npz"
  np.savez(
    demo,
    robot_name="q1_v3",
    asset_sha256=robot.asset_sha256,
    robot_joint_names=robot.joint_names,
    root_quat_order="wxyz",
    sample_alignment="pre_action",
    fps=50,
    stand_passed=True,
    consecutive_standing_steps=100,
    actor_obs=np.zeros((4, robot.obs_dim), dtype=np.float32),
    actions=latent,
    phase_ids=np.array([0, 0, 1, 2]),
    joint_target_rad=command,
  )
  targets, actions, sha = searcher.prefix_targets(demo, robot, "cpu")
  np.testing.assert_array_equal(targets, command[1:3])
  np.testing.assert_array_equal(actions, latent[:2])
  assert sha == digest(demo)


def low_support(robot):
  # A symmetric, two-foot crouch used as a positive control for the gate.
  # The two setpoints compensate gravity under the simulated PD controller.
  qpos = robot.model.qpos0.copy()
  qpos[2] = 0.31338
  qpos[3:7] = np.array([0.98849, 0, 0.15128, 0]) / np.hypot(0.98849, 0.15128)
  target = np.zeros(robot.model.nu)
  for side, sign in (("left", 1), ("right", -1)):
    for joint, pose, setpoint in (
      ("hip_pitch", -1.37, -1.3124),
      ("hip_roll", sign * 0.0024, sign * 0.043),
      ("hip_yaw", -sign * 0.0087, -sign * 0.0549),
      ("knee", 1.6544, 1.48477),
      ("ankle_pitch", -0.67935, -0.6667),
      ("ankle_roll", sign * 0.1332, sign * 0.041),
      ("elbow", 0.15, 0.147),
    ):
      i = robot.joint_names.index(f"{side}_{joint}_joint")
      qpos[7 + i], target[i] = pose, setpoint
  return qpos, target


def test_cem_keeps_nominal_and_replays_saved_candidates(tmp_path, monkeypatch):
  robot = Q1Robot(XML)
  pose, target = low_support(robot)
  start_path = tmp_path / "start.npz"
  np.savez(
    start_path,
    robot_name="q1_v3",
    asset_sha256=robot.asset_sha256,
    robot_joint_names=robot.joint_names,
    root_quat_order="wxyz",
    pose_class=["low_support"],
    qpos=pose[None],
    qvel=np.zeros((1, robot.model.nv)),
    joint_target_rad=target[None],
  )
  targets = torch.tensor(target, dtype=torch.float32).repeat(12, 1)
  nominal = torch.zeros_like(targets)
  monkeypatch.setattr(
    searcher, "prefix_targets", lambda *args: (targets, nominal, "test-demo")
  )
  for name in ("LOCAL_RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE"):
    monkeypatch.delenv(name, raising=False)
  output = tmp_path / "rank_output"
  searcher.search(
    searcher.Config(
      XML,
      start_path,
      tmp_path / "fixture",
      output,
      device="cpu",
      population=8,
      generations=2,
      settle_steps=4,
      candidate_count=3,
    )
  )
  # Reproduce every row with the independent CPU meter used for handoff.
  # This starts in support; it exercises ranking, settling and replay, not get-up.
  starts = RecoveryStarts.load(start_path, robot, "cpu")
  env = RecoveryEnv(robot, starts, 1, "cpu")
  meter = SupportMeter(env)
  ids = torch.zeros(1, dtype=torch.long)
  with np.load(output / "rank0_start0.npz", allow_pickle=False) as bank:
    assert bank["is_nominal"].tolist() == [True, False, False, False]
    assert bank["actions"].shape == (4, 16, robot.model.nu)
    assert bank["starts_sha256"].item() == digest(start_path)
    assert (bank["start_indices"] == 0).all()
    np.testing.assert_allclose(bank["actions"][0], 0.0, atol=1e-6)
    assert bank["longest_ready_steps"][0] == 16
    assert np.unique(bank["actions"], axis=0).shape[0] == 4
    for row, sequence in enumerate(bank["actions"]):
      env.reset(ids, ids)
      streak = longest = 0
      for action in torch.from_numpy(sequence):
        previous = env.simulator.last_action.clone()
        env.step(action[None])
        movement = (env.simulator.last_action - previous) * env.simulator.action_scale
        assert movement.abs().max() <= TARGET_STEP_RAD + 5e-7
        flags = env.support_contacts[0]
        ready = bool(flags[:2].all() and not flags[2]) and meter.read().in_basin(0.005)
        streak = streak + 1 if ready else 0
        longest = max(longest, streak)
      assert longest == bank["longest_ready_steps"][row]
