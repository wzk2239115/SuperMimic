"""First-rise trajectory constraints and a searchable Q1 recovery controller."""

from dataclasses import dataclass

import torch

from supermimic.recovery_floor import FloorRecoveryEnv
from supermimic.recovery_side_settle import NativeSideController, Settings, SideSettler
from supermimic.robot import normalize_quat, quat_apply, quat_inverse

HOLD = 500
# Simulation quality limits, applied at the 50 Hz control rate.
FAST_JOINT = 12.0
QUIET_JOINT = 0.25


class CleanFloorEnv(FloorRecoveryEnv):
  # Read head contact from the same solver constraints as foot and body support.
  _contact_channels = 4

  def __init__(self, robot, *args, physics_timestep=0.002, friction=None, **kwargs):
    self.physics_timestep = physics_timestep
    self.motor_period = 0.002
    if friction is not None:
      robot.model.geom_friction[robot.model.geom("floor").id, 0] = friction
    super().__init__(robot, *args, **kwargs)

  @staticmethod
  def _contact_roles(model):
    roles = FloorRecoveryEnv._contact_roles(model)
    roles[model.geom_bodyid == model.body("head_link").id] = 4
    return roles

  def _active_contacts(self):
    flags = super()._active_contacts()
    self.head_contact = flags[:, 3]
    return torch.stack(
      (flags[:, 0], flags[:, 1], flags[:, 2] | self.head_contact), dim=1
    )


@dataclass(frozen=True)
class CleanSettings(Settings):
  # The defaults reproduce the original controller, including its raw floor commands.
  response: float = 1.0
  floor_rate: float = 1.0
  entry_spin: float = 100.0
  pitch_velocity: float = 0.0
  roll_velocity: float = 0.0


class CleanSettler(SideSettler):
  def __init__(self, env, configs):
    super().__init__(env, configs)

    def column(name):
      return self.nominal.new_tensor([getattr(cfg, name) for cfg in configs])

    self.response = column("response")[:, None]
    self.rate = column("floor_rate")[:, None]
    self.spin_limit = column("entry_spin")
    self.pitch_gain = column("pitch_velocity")
    self.roll_gain = column("roll_velocity")
    self.pitch_joints = [
      env.robot.joint_names.index(s + "_ankle_pitch_joint") for s in ("left", "right")
    ]
    self.previous = torch.zeros_like(self.nominal)

  def balance_target(self):
    target = super().balance_target()
    sim = self.env.simulator
    vel = quat_apply(quat_inverse(normalize_quat(sim.qpos[:, 3:7])), sim.qvel[:, :3])
    target[:, self.pitch_joints] += (self.pitch_gain * vel[:, 0]).clamp(-0.15, 0.15)[
      :, None
    ]
    target[:, self.ankles] += (self.roll_gain * vel[:, 1]).clamp(-0.15, 0.15)[:, None]
    return target

  def action(self, policy):
    raw = super().action(policy)
    # Filter increments of physical joint targets. Avoid round-trip error for the incumbent.
    delta = raw.tanh()
    floor = self.trigger[:, None] == 0
    limit = torch.where(floor, self.rate, 1.0)
    smooth = torch.lerp(self.previous, delta.clamp(-limit, limit), self.response)
    self.previous = smooth
    return torch.where(
      (self.response == 1) & (limit == 1), raw, smooth.clamp(-0.99999, 0.99999).atanh()
    )

  def observe(self, step, loads, feet, torso):
    spin = self.env.simulator.qvel[:, 3:6].norm(dim=1)
    super().observe(
      step, loads, feet, torch.where(spin <= self.spin_limit, torso, -1.0)
    )


class CleanMonitor:
  """Latch violations across the whole rollout, independently of controller handoff timing."""

  reasons = (
    "excess_joint_speed",
    "fell_after_lift",
    "body_contact_after_lift",
    "returned_to_floor_controller",
    "head_recontact",
    "airborne",
  )

  def __init__(self, like):
    self.fast, self.rising, self.low, self.touch = [
      torch.zeros_like(like) for _ in range(4)
    ]
    self.armed = like.bool().clone().fill_(False)
    self.peak = torch.zeros_like(like, dtype=torch.float32)
    self.failure = torch.zeros_like(like)
    self.first_lift = torch.zeros_like(like)
    self.flight = torch.zeros_like(like)
    self.head_free = torch.zeros_like(like)
    self.head_cleared = torch.zeros_like(like, dtype=torch.bool)

  def update(self, tick, h, flags, joint_speed, handed_off, retries, head_contact):
    feet = flags[:, :2].all(-1) & ~flags[:, 2]
    self.rising = torch.where((feet & (h >= 0.32)) | (h >= 0.37), self.rising + 1, 0)
    self.armed |= (self.rising >= 3) | handed_off
    self.first_lift = torch.where(
      self.armed & (self.first_lift == 0), tick, self.first_lift
    )
    self.peak = torch.where(self.armed, torch.maximum(self.peak, h), 0.0)
    self.low = torch.where(
      self.armed & ((h < 0.22) | (h < self.peak - 0.12)), self.low + 1, 0
    )
    self.touch = torch.where(self.armed & flags[:, 2], self.touch + 1, 0)
    self.fast = torch.where(joint_speed > FAST_JOINT, self.fast + 1, 0)
    self.flight = torch.where(~flags.any(-1), self.flight + 1, 0)
    self.head_free = torch.where(head_contact, 0, self.head_free + 1)
    self.head_cleared |= self.head_free >= 5
    for code, violation in enumerate(
      (
        self.fast >= 3,
        self.low >= 3,
        self.touch >= 3,
        retries > 0,
        self.head_cleared & head_contact,
        self.flight >= 5,
      ),
      1,
    ):
      self.failure = torch.where((self.failure == 0) & violation, code, self.failure)


class NativeCleanController(NativeSideController):
  def __init__(self, env, model, settings):
    self.control = CleanSettler(env, [settings])
    self.model = model
    self.monitor = CleanMonitor(self.control.first)
    self.stop_reason = None

  def action(self, obs):
    act = self.control.action(self.model.deterministic(obs))
    token = 2 if self.control.trigger.item() else int(self.model.token_ids(obs).item())
    return act, token

  def quiet_standing(self):
    return bool(self.control.env.simulator.qvel[:, 6:].abs().amax() <= QUIET_JOINT)

  def observe(self, step, flags, support):
    super().observe(step, flags, support)
    env = self.control.env
    observed = env.support_contacts
    if support is not None and support.other_contacts:
      observed = observed.clone()
      observed[:, 2] = True
    self.monitor.update(
      step,
      env.simulator.qpos[:, 2],
      observed,
      env.simulator.qvel[:, 6:].abs().amax(-1),
      self.control.first > 0,
      self.control.retries,
      env.head_contact,
    )
    code = self.monitor.failure.item()
    if code:
      self.stop_reason = self.monitor.reasons[code - 1]

  def trace_sample(self, quiet):
    env = self.control.env
    sim = env.simulator
    targets = (
      env.robot.default_q
      + sim.context[:, env.robot.context_layout.motor_offset]
      + sim.action_scale * sim.last_action
    )
    return dict(
      qvel=sim.cpu_data[0].qvel.copy(),
      joint_target_rad=targets[0].numpy().copy(),
      foot_load_bw=env.foot_load_bw[0].numpy().copy(),
      head_floor_contact=env.head_contact.item(),
      strict_quiet_stand=bool(quiet),
    )

  def report(self):
    return {
      **super().report(),
      "first_lift_guard_step": self.monitor.first_lift.item() or None,
    }
