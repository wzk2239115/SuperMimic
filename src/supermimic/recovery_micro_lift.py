"""Train a short rise while keeping both Q1 feet loaded in simulation."""

import mujoco
import numpy as np
import torch
import warp as wp
from torch import Tensor

from supermimic.recovery_crouch import _crouch_features
from supermimic.recovery_env import RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot, quat_apply


@wp.kernel
def _accumulate_loaded_contacts(
  geoms: wp.array(dtype=wp.vec2i),
  worlds: wp.array(dtype=int),
  dimensions: wp.array(dtype=int),
  addresses: wp.array2d(dtype=int),
  force: wp.array2d(dtype=float),
  contact_count: wp.array(dtype=int),
  geom_roles: wp.array(dtype=int),
  pyramidal: bool,
  contacts: wp.array2d(dtype=int),
  foot_load: wp.array2d(dtype=float),
):
  index = wp.tid()
  if index >= contact_count[0]:
    return
  address = addresses[index, 0]
  if address < 0 or address >= force.shape[1]:
    return
  first, second = geoms[index][0], geoms[index][1]
  if first < 0 or second < 0:
    return
  role = int(-1)
  if geom_roles[first] == 0:
    role = geom_roles[second]
  elif geom_roles[second] == 0:
    role = geom_roles[first]
  if role <= 0:
    return
  world = worlds[index]
  wp.atomic_max(contacts, world, role - 1, 1)
  if role > 2:
    return

  # The normal component is the sum of pyramid edge forces. With an
  # elliptic cone or one-dimensional contact it is the first component.
  normal = force[world, address]
  if pyramidal and dimensions[index] > 1:
    stop = wp.min(address + 2 * (dimensions[index] - 1), force.shape[1])
    for edge in range(address + 1, stop):
      normal += force[world, edge]
  wp.atomic_add(foot_load, world, role - 1, wp.max(normal, 0.0))


def supported_micro_lift(env: "MicroLiftRecoveryEnv", state: Tensor) -> Tensor:
  """Check the height, loaded feet, torso and dynamic balance of a live state."""
  height, upright, _ = _crouch_features(env, state)
  forward, lateral, width, _ = env._balance_metrics(state)
  return (
    (height >= env.min_height_m)
    & (height <= env.max_height_m)
    & (upright >= 0.88)
    & (state[:, 29:32].norm(dim=-1) <= 0.14)
    & (state[:, 32:35].norm(dim=-1) <= 0.35)
    & (state[:, 35:57].abs().amax(dim=-1) <= 0.80)
    & (forward.abs() <= 0.065)
    & (lateral.abs() <= (0.40 * width).clamp(max=0.045))
    & (width >= 0.06)
    & env.support_contacts[:, :2].all(dim=-1)
    & ~env.support_contacts[:, 2]
    & (env.foot_load_bw.min(dim=-1).values >= 0.10)
    & (env.foot_load_bw.sum(dim=-1) >= 0.65)
  )


class MicroLiftRecoveryEnv(RecoveryEnv):
  """Raise the pelvis to a low, centered crouch with continuous foot support.

  Both backends measure normal loads in the last solved physics substep.
  The extrapolated COM is measured against the two sole centers, a training
  approximation to the loaded contact polygon used by independent CPU replay.
  """

  def __init__(
    self,
    robot: Q1Robot,
    starts: RecoveryStarts,
    num_envs: int,
    device: str,
    episode_steps: int = 500,
    stand_steps: int = 100,
    randomize: bool = False,
    *,
    min_height_m: float = 0.28,
    max_height_m: float = 0.32,
    balance_weight: float = 0.35,
  ):
    if not 0.0 < min_height_m < max_height_m < float(robot.model.qpos0[2]):
      raise ValueError("Micro-lift heights must define a band below standing")
    if not 0.0 <= balance_weight <= 1.0:
      raise ValueError("Micro-lift balance weight must be in [0, 1]")
    super().__init__(
      robot, starts, num_envs, device, episode_steps, stand_steps, randomize
    )
    self.min_height_m = min_height_m
    self.max_height_m = max_height_m
    self.target_height_m = 0.5 * (min_height_m + max_height_m)
    self.balance_weight = balance_weight
    self.standing_goal = False
    self.foot_ids = [
      robot.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")
    ]
    # Midpoint of the four sole collision markers in each Q1 foot frame.
    self.sole_center = robot.default_q.new_tensor([0.0225, 0.0, -0.0391])
    self.gravity = -float(robot.model.opt.gravity[2])
    if self.gravity <= 0.0 or np.any(robot.model.opt.gravity[:2]):
      raise ValueError("Micro-lift balance needs downward gravity on a level floor")
    self.nominal_mass = self.simulator.default_mass
    self.nominal_ipos = self.simulator.default_ipos
    total_mass = self.nominal_mass.sum()
    self.mass_fraction = (self.nominal_mass / total_mass).repeat(num_envs, 1)
    self.local_com = self.nominal_ipos.repeat(num_envs, 1, 1)
    self.body_weight = (total_mass * self.gravity).repeat(num_envs)
    self.foot_load_bw = torch.zeros((num_envs, 2), device=device)
    if device.startswith("cuda"):
      self._warp_foot_load = wp.zeros((num_envs, 2), dtype=wp.float32, device=device)
      self._pyramidal = robot.model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL

  @torch.no_grad()
  def reset(self, ids: Tensor, start_indices: Tensor) -> tuple[Tensor, Tensor]:
    observations = super().reset(ids, start_indices)
    layout, robot = self.robot.context_layout, self.robot
    context = self.simulator.context[ids]
    mass = self.nominal_mass.expand(len(ids), -1).clone()
    mass[:, robot.torso_id] += context[:, layout.torso_added_mass].squeeze(-1)
    total = mass.sum(dim=-1)
    self.mass_fraction[ids] = mass / total[:, None]
    self.local_com[ids, robot.root_id] = (
      self.nominal_ipos[robot.root_id] + context[:, layout.root_com]
    )
    self.body_weight[ids] = total * self.gravity
    self.foot_load_bw[ids] = 0
    return observations

  def _active_contacts(self) -> Tensor:
    if self.device.startswith("cuda"):
      data = self.simulator.warp_data
      with wp.ScopedStream(
        wp.stream_from_torch(torch.cuda.current_stream(self.device))
      ):
        self._warp_contacts.zero_()
        self._warp_foot_load.zero_()
        wp.launch(
          _accumulate_loaded_contacts,
          dim=data.naconmax,
          inputs=[
            data.contact.geom,
            data.contact.worldid,
            data.contact.dim,
            data.contact.efc_address,
            data.efc.force,
            data.nacon,
            self._warp_geom_roles,
            self._pyramidal,
          ],
          outputs=[self._warp_contacts, self._warp_foot_load],
          device=self.device,
        )
      self.foot_load_bw.copy_(
        wp.to_torch(self._warp_foot_load) / self.body_weight[:, None]
      )
      return wp.to_torch(self._warp_contacts).bool()

    flags = np.zeros((self.num_envs, self._contact_channels), dtype=np.bool_)
    loads = np.zeros((self.num_envs, 2), dtype=np.float32)
    wrench = np.zeros(6)
    for world, (model, data) in enumerate(
      zip(self.simulator.cpu_models, self.simulator.cpu_data, strict=True)
    ):
      for index, contact in enumerate(data.contact):
        if contact.efc_address < 0 or min(contact.geom) < 0:
          continue
        first, second = self._geom_roles[contact.geom]
        role = second if first == 0 else first if second == 0 else 0
        if role <= 0:
          continue
        flags[world, role - 1] = True
        if role <= 2:
          mujoco.mj_contactForce(model, data, index, wrench)
          loads[world, role - 1] += max(float(wrench[0]), 0.0)
    self.foot_load_bw.copy_(torch.from_numpy(loads) / self.body_weight[:, None])
    return torch.from_numpy(flags)

  def _balance_metrics(self, state: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    position, rotation, velocity, angular = self.robot.kinematics(state)
    offset = quat_apply(rotation, self.local_com)
    mass = self.mass_fraction[..., None]
    com = ((position + offset) * mass).sum(dim=1)
    speed = ((velocity + torch.linalg.cross(angular, offset)) * mass).sum(dim=1)
    feet = position[:, self.foot_ids] + quat_apply(
      rotation[:, self.foot_ids], self.sole_center
    )
    midpoint = feet.mean(dim=1)
    height = (com[:, 2] - midpoint[:, 2]).clamp_min(0.05)
    capture = com[:, :2] + speed[:, :2] * (height / self.gravity).sqrt()[:, None]

    # Express balance relative to the stance, including a yawed or offset root.
    span = feet[:, 0, :2] - feet[:, 1, :2]
    width = span.norm(dim=-1)
    left = span / width.clamp_min(1e-6)[:, None]
    relative = capture - midpoint[:, :2]
    forward = relative[:, 0] * left[:, 1] - relative[:, 1] * left[:, 0]
    lateral = (relative * left).sum(dim=-1)
    return forward, lateral, width, speed[:, :2].norm(dim=-1)

  def _is_standing(self, state: Tensor) -> Tensor:
    if self.standing_goal:
      return super()._is_standing(state)
    return supported_micro_lift(self, state)

  def _stand_potential(self, state: Tensor) -> Tensor:
    if self.standing_goal:
      return super()._stand_potential(state)
    height, upright, knees = _crouch_features(self, state)
    height_score = (1 - (height - self.target_height_m).abs() / 0.18).clamp(0, 1)
    upright_score = ((1 + upright) * 0.5).clamp(0, 1)
    knee_score = (1 - ((knees - 1.75) / 1.4).square().mean(dim=-1)).clamp(0, 1)
    posture = 0.66 * height_score + 0.20 * upright_score + 0.14 * knee_score
    if not self.balance_weight:
      return posture
    forward, lateral, _, speed = self._balance_metrics(state)
    balance = (
      1
      + (forward / 0.08).square()
      + (lateral / 0.04).square()
      + (speed / 0.25).square()
    ).reciprocal()
    return (1 - self.balance_weight) * posture + self.balance_weight * balance

  @torch.no_grad()
  def step(self, action: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    actor, critic, reward, success, timeout = super().step(action)
    if not self.standing_goal:
      # Increase the incentive for shared load as the pelvis rises. A barely
      # touching foot has near-zero credit regardless of its contact flag.
      progress = (1 + (self.simulator.qpos[:, 2] - self.min_height_m) / 0.12).clamp(
        0, 1
      )
      balance = (2 * self.foot_load_bw.min(dim=-1).values).clamp(0, 1)
      balance *= ~self.support_contacts[:, 2]
      reward += 0.02 * progress * (2 * balance - 1)
    return actor, critic, reward, success, timeout
