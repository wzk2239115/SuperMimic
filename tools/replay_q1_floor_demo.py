"""Re-run the complete source recording once, independently of any live handoff."""

from pathlib import Path

import mujoco
import numpy as np
import torch
from generate_q1_random_falls import (
  JOINT_LIMIT_TOLERANCE_RAD,
  MAX_PENETRATION_M,
  FallSampler,
)

from supermimic.recovery_bridge_eval import SupportMeter
from supermimic.recovery_deep_teacher import STAND_STEPS
from supermimic.recovery_fall_eval import strict_floor_standing
from supermimic.recovery_floor import FloorRecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.recovery_token_actor import load_demonstration
from supermimic.robot import Q1Robot


def floor_measurement(sampler, qpos, qvel):
  model, data = sampler.model, sampler.data
  mujoco.mj_resetData(model, data)
  data.qpos[:] = qpos
  data.qvel[:] = qvel
  mujoco.mj_forward(model, data)
  torso = data.xmat[sampler.torso].reshape(3, 3)[2]
  depth = max((max(0.0, -float(c.dist)) for c in data.contact), default=0.0)
  links = {
    model.body(int(model.geom_bodyid[g])).name
    for c in data.contact
    if sampler.floor in c.geom and c.efc_address >= 0
    for g in c.geom
    if g != sampler.floor
  }
  if (
    not np.isfinite(qpos).all()
    or not np.isfinite(qvel).all()
    or qpos[2] > 0.25
    or torso[2] > 0.72
    or not sampler.is_still()
    or depth > MAX_PENETRATION_M
    or np.any(qpos[7:] < sampler.lower - JOINT_LIMIT_TOLERANCE_RAD)
    or np.any(qpos[7:] > sampler.upper + JOINT_LIMIT_TOLERANCE_RAD)
    or not links.difference(sampler.feet)
  ):
    raise ValueError(
      "Expected a physical floor start with slow motion and non-foot support"
    )
  return {
    "pelvis_height_m": float(qpos[2]),
    "torso_up_cos": float(torso[2]),
    "torso_forward_world_z": float(torso[0]),
    "max_penetration_m": depth,
    "ground_links": sorted(links),
  }


def reset_reference(env: FloorRecoveryEnv, meter: SupportMeter, bank: Path, demo: Path):
  """Reset row zero without rounding the reference's native free-joint velocity."""
  with (
    np.load(bank, allow_pickle=False) as starts,
    np.load(demo, allow_pickle=False) as ref,
  ):
    for k in ("qpos", "qvel", "joint_target_rad"):
      if not np.array_equal(starts[k][0], ref[k][0]):
        raise ValueError(f"Bank row zero must be the original demonstration's {k}")
    ids = torch.zeros(1, dtype=torch.long)
    env.reset(ids, ids)
    meter.live.qpos[:] = ref["qpos"][0]
    meter.live.qvel[:] = ref["qvel"][0]
    last_action = torch.from_numpy(ref["actor_obs"][0, -env.action_dim :])
    env.simulator.last_action[0] = last_action
    target = (
      env.robot.default_q
      + env.simulator.context[0, env.robot.context_layout.motor_offset]
      + env.simulator.action_scale * last_action
    ).numpy()
    if not np.allclose(target, ref["joint_target_rad"][0], atol=5e-7, rtol=0):
      raise ValueError("Reference observation and reset actuator setpoint disagree")
  mujoco.mj_forward(meter.model, meter.live)
  env.simulator._sync_cpu()
  return env.observations()


@torch.inference_mode()
def replay_recorded_demo(xml: Path, starts: Path, demo: Path) -> dict:
  torch.set_num_threads(1)
  robot = Q1Robot(xml)
  record = load_demonstration(demo, robot, "cpu")
  bank = RecoveryStarts.load(starts, robot, "cpu")
  if len(record.actions) < STAND_STEPS:
    raise ValueError("Demonstration is shorter than the strict standing dwell")
  env = FloorRecoveryEnv(robot, bank, 1, "cpu", len(record.actions), STAND_STEPS)
  meter = SupportMeter(env)
  reset_reference(env, meter, starts, demo)
  initial = floor_measurement(FallSampler(robot), meter.live.qpos, meter.live.qvel)
  run = longest = executed = 0
  confirmed = None
  numeric_error = False
  for step, action in enumerate(record.actions, start=1):
    previous = meter.live.time
    try:
      env.step(action[None])
    except FloatingPointError:
      numeric_error = True
      break
    if abs(meter.live.time - previous - 0.02) > 1e-7 or meter.live.warning.number.any():
      numeric_error = True
      break
    executed = step
    flags = env.support_contacts[0].numpy()
    standing = False
    if flags[:2].all() and not flags[2] and int(env.stand_count[0]) > 0:
      support = meter.read()
      standing = strict_floor_standing(env, meter, support)
    run = run + 1 if standing else 0
    longest = max(longest, run)
    if run == STAND_STEPS and confirmed is None:
      confirmed = step
  passed = confirmed is not None and not numeric_error
  return {
    "start_index": 0,
    "initial_floor_measurement": initial,
    "stand_passed": passed,
    "stand_confirmed_step": confirmed,
    "longest_strict_stand_steps": longest,
    "required_stand_steps": STAND_STEPS,
    "recorded_actions": len(record.actions),
    "evaluated_steps": executed,
    "demonstration_sha256": record.sha256,
    "failure": "simulation_error"
    if numeric_error
    else (None if passed else "recorded_actions_did_not_hold_stand"),
  }
