"""Batched Q1 handoff, load-aware settling and return to floor recovery."""

from dataclasses import dataclass

import torch

from supermimic.recovery_balance import nominal_upright_target, upright_teacher_actions
from supermimic.recovery_crouch import _crouch_features
from supermimic.robot import normalize_quat


@dataclass(frozen=True)
class Settings:
  height: float = 0.40
  torso_cos: float = 0.80
  dwell: int = 5
  ramp: int = 50
  load_gain: float = 0.0
  knee_flex: float = 0.20
  retry: bool = False


class SideSettler:
  def __init__(self, env, configs):
    self.env = env
    if len(configs) != env.num_envs:
      raise ValueError("One controller setting is required per world")

    def field(name):
      return torch.tensor([getattr(c, name) for c in configs], device=env.device)

    self.height, self.torso_cos, self.dwell, self.ramp = map(
      field, ("height", "torso_cos", "dwell", "ramp")
    )
    self.load_gain, self.retry = map(field, ("load_gain", "retry"))
    self.nominal = nominal_upright_target(env).repeat(env.num_envs, 1)
    self.ankles = [
      env.robot.joint_names.index(s + "_ankle_roll_joint") for s in ("left", "right")
    ]
    # Flex hip and ankle with the knee to keep the nominal trunk vertical.
    flex = field("knee_flex") - 0.20
    for side in ("left", "right"):
      for joint, factor in (("knee", 1.0), ("hip_pitch", -0.5), ("ankle_pitch", -0.5)):
        self.nominal[:, env.robot.joint_names.index(side + "_" + joint + "_joint")] += (
          factor * flex
        )
    self.entry = torch.zeros_like(self.nominal)
    self.ready = torch.zeros_like(self.dwell)
    self.lost = torch.zeros_like(self.dwell)
    self.trigger = torch.zeros_like(self.dwell)
    self.first = torch.zeros_like(self.dwell)
    self.retries = torch.zeros_like(self.dwell)
    self.imbalance = torch.zeros_like(self.height)
    self.tick = 0

  def balance_target(self):
    t = ((self.tick - self.trigger + 1) / self.ramp).clamp(0, 1)
    anchor = torch.lerp(self.entry, self.nominal, (t * t * (3 - 2 * t))[:, None])
    anchor[:, self.ankles] += (self.load_gain * self.imbalance * t)[:, None]
    return anchor

  def balance_action(self):
    return upright_teacher_actions(self.env, self.balance_target())

  def action(self, floor_action):
    return torch.where((self.trigger > 0)[:, None], self.balance_action(), floor_action)

  def observe(self, step, loads, feet, torso):
    env = self.env
    q = env.simulator.qpos
    up = 1 - 2 * normalize_quat(q[:, 3:7])[:, 1:3].square().sum(-1)
    ok = (
      feet
      & (loads.amin(-1) >= 0.08)
      & (loads.sum(-1) >= 0.60)
      & (q[:, 2] > self.height)
      & (torso >= self.torso_cos)
      & (up >= 0.94)
      & (q[:, env.knees] < 0.60).all(-1)
    )
    self.ready = torch.where(ok & (self.trigger == 0), self.ready + 1, 0)
    enter = self.ready >= self.dwell
    demand = (
      env.robot.default_q
      + env.simulator.context[:, env.robot.context_layout.motor_offset]
      + env.simulator.action_scale * env.simulator.last_action
    )
    self.entry = torch.where(enter[:, None], demand, self.entry)
    self.first = torch.where(enter & (self.first == 0), step, self.first)
    self.trigger = torch.where(enter, step, self.trigger)
    imbalance = ((loads[:, 0] - loads[:, 1]) / loads.sum(-1).clamp_min(0.1)).clamp(
      -1, 1
    )
    self.imbalance = torch.where(
      self.trigger > 0, 0.85 * self.imbalance + 0.15 * imbalance, 0.0
    )
    lost = (q[:, 2] < 0.30) | ((~feet) & (q[:, 2] < 0.36))
    self.lost = torch.where(lost & (self.trigger > 0), self.lost + 1, 0)
    leave = (self.lost >= 8) & self.retry
    self.trigger = torch.where(leave, 0, self.trigger)
    self.retries += leave.long()
    self.tick = step

  def observe_warp(self, step):
    _, torso, _ = _crouch_features(self.env, self.env.simulator.qpos)
    flags = self.env.support_contacts
    self.observe(
      step, self.env.foot_load_bw, flags[:, :2].all(-1) & ~flags[:, 2], torso
    )


class NativeSideController:
  stop_reason = None

  def __init__(self, env, model, settings):
    self.control = SideSettler(env, [settings])
    self.model = model

  def action(self, obs):
    if self.control.trigger.item():
      return self.control.balance_action(), 2
    return self.model.deterministic(obs), int(self.model.token_ids(obs).item())

  def observe(self, step, flags, support):
    env = self.control.env
    loads = env.foot_load_bw.clone()
    feet = bool(support is not None and not support.other_contacts)
    torso = 0.0 if support is None else support.torso_up_cos
    if support is not None:
      loads[0] = loads.new_tensor(support.foot_load_bw)
    self.control.observe(
      step, loads, torch.tensor([feet]), torch.tensor([torso], dtype=torch.float64)
    )

  def report(self):
    return {
      "handoff_step": int(self.control.first.item()) or None,
      "return_to_floor_count": int(self.control.retries.item()),
    }

  def horizon_reason(self):
    return None
