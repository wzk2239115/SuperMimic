"""Replay the face-up reference and combine its hand-prop frames with random falls."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from supermimic.recovery_env import TARGET_STEP_RAD, RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot

ANCHOR_STEPS = (80, 88, 94)
ANCHOR_LABELS = ("prop_early", "prop_landing", "prop_centered")
REFERENCE = Path(__file__).with_name("q1_face_up_bridge_reference.npz")


def prepare(xml: Path, random_falls: Path, output: Path) -> None:
  robot = Q1Robot(xml)
  starts = RecoveryStarts.load(REFERENCE, robot, "cpu")
  RecoveryStarts.load(random_falls, robot, "cpu")
  # Use the same bounded archived setpoint in setup and final continuous replay.
  initial_target = starts.states[:, 7:29].clamp(*robot.joint_limits.T)
  starts = replace(starts, joint_targets=initial_target)
  env = RecoveryEnv(robot, starts, 1, "cpu")
  ids = torch.zeros(1, dtype=torch.long)
  env.reset(ids, ids)
  data = env.simulator.cpu_data[0]
  joint_targets = [initial_target[0].numpy().copy()]
  commands = []
  contacts = []
  with np.load(REFERENCE, allow_pickle=False) as reference:
    # The original reset arrays must round-trip without frame conversions.
    qpos, qvel = [reference["qpos"][0]], [reference["qvel"][0]]
    desired = torch.as_tensor(reference["targets_rad"])
  for step, target in enumerate(desired):
    previous = robot.default_q + env.simulator.action_scale * env.simulator.last_action
    command = ((target - previous) / TARGET_STEP_RAD).clamp(-0.99, 0.99).atanh()
    commands.append(command[0].numpy().copy())
    env.step(command)
    if step in ANCHOR_STEPS:
      contacts.append(env.support_contacts[0].tolist())
      qpos.append(data.qpos.copy())
      qvel.append(data.qvel.copy())
      applied = robot.default_q + env.simulator.action_scale * env.simulator.last_action
      joint_targets.append(applied[0].numpy().copy())
  with np.load(random_falls, allow_pickle=False) as falls:
    labels = np.asarray(("reference_face_up", *ANCHOR_LABELS, *falls["pose_class"]))
    targets = np.asarray(falls.get("joint_target_rad", falls["qpos"][:, 7:29]))
    with output.open("xb") as stream:
      np.savez_compressed(
        stream,
        qpos=np.concatenate((qpos, falls["qpos"])),
        qvel=np.concatenate((qvel, falls["qvel"])),
        joint_target_rad=np.concatenate((joint_targets, targets)),
        pose_class=labels,
        robot_name="q1_v3",
        root_quat_order="wxyz",
        asset_sha256=robot.asset_sha256,
        robot_joint_names=np.asarray(robot.joint_names),
        prefix_actions=np.stack(commands),
        prefix_lengths=np.asarray(
          (0, *(i + 1 for i in ANCHOR_STEPS), *[0] * len(targets))
        ),
      )
  print(
    json.dumps(
      {
        "bridge_start_bank": str(output),
        "pre_release_contact_flags": dict(zip(ANCHOR_LABELS, contacts, strict=True)),
      }
    ),
    flush=True,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robot-xml", type=Path, required=True)
  parser.add_argument("--random-falls", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  torch.set_num_threads(1)
  prepare(args.robot_xml, args.random_falls, args.output)


if __name__ == "__main__":
  main()
