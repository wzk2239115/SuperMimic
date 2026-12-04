"""Goal-based Q1 standing recovery with matched CPU and CUDA contact checks."""

import mujoco
import numpy as np
import torch
import warp as wp
from torch import Tensor

from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import Q1Robot, normalize_quat, quat_apply, quat_inverse
from supermimic.simulator import Q1Simulator

TARGET_STEP_RAD = 0.06


@wp.kernel
def _accumulate_floor_contacts(
  geom: wp.array(dtype=wp.vec2i),
  world_id: wp.array(dtype=int),
  efc_address: wp.array2d(dtype=int),
  nacon: wp.array(dtype=int),
  geom_role: wp.array(dtype=int),
  support: wp.array2d(dtype=int),
):
  index = wp.tid()
  if index >= nacon[0] or efc_address[index, 0] < 0:
    return
  first = geom[index][0]
  second = geom[index][1]
  if first < 0 or second < 0:
    return
  first_role = geom_role[first]
  second_role = geom_role[second]
  if first_role == 0 and second_role > 0:
    wp.atomic_max(support, world_id[index], second_role - 1, 1)
  elif second_role == 0 and first_role > 0:
    wp.atomic_max(support, world_id[index], first_role - 1, 1)


def _find_geom_roles(model: mujoco.MjModel) -> np.ndarray:
  """Map geoms to floor (0), left foot (1), right foot (2), or other (3)."""
  floor = (model.geom_bodyid == 0) & (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
  if np.count_nonzero(floor) != 1:
    raise ValueError("Recovery needs one flat world plane")
  roles = np.full(model.ngeom, 3, dtype=np.int32)
  roles[floor] = 0
  for role, side in enumerate(("left", "right"), start=1):
    foot = model.body(f"{side}_ankle_roll_link").id
    roles[model.geom_bodyid == foot] = role
  return roles


class RecoveryEnv:
  """Vectorized, reference-free task. The caller resets completed worlds.

  The actor observes only joint/IMU features and its previous command. The
  critic additionally sees simulated root height/velocity and active contacts.
  """

  physics_timestep = 0.002
  motor_period = None
  _contact_channels = 3

  def __init__(
    self,
    robot: Q1Robot,
    starts: RecoveryStarts,
    num_envs: int,
    device: str,
    episode_steps: int = 500,
    stand_steps: int = 100,
    randomize: bool = False,
  ):
    if num_envs < 1 or not 1 <= stand_steps <= episode_steps:
      raise ValueError("Recovery requires worlds and 1 <= stand_steps <= episode_steps")
    if device != "cpu" and not device.startswith("cuda"):
      raise ValueError("Recovery supports CPU MuJoCo or CUDA MuJoCo Warp")
    self.robot = robot.to(device)
    self.device = device
    self.num_envs = num_envs
    self.episode_steps = episode_steps
    self.stand_steps = stand_steps
    self.randomize = randomize
    self.actor_obs_dim = robot.obs_dim
    self.critic_obs_dim = robot.obs_dim + 9
    self.action_dim = robot.model.nu
    self.nominal_height = float(robot.model.qpos0[2])
    if self.nominal_height <= 0:
      raise ValueError("Recovery needs a positive nominal pelvis height")
    self.start_states = starts.states.to(device=device, dtype=torch.float32)
    self.start_targets = (
      starts.joint_targets.to(device=device, dtype=torch.float32)
      if starts.joint_targets is not None
      else None
    )
    if self.start_states.ndim != 2 or self.start_states.shape[1] != robot.state_dim:
      raise ValueError("Recovery starts must be full Q1 simulator states")
    if not len(self.start_states) or not torch.isfinite(self.start_states).all():
      raise ValueError("Recovery needs finite start states")
    if self.start_targets is not None and (
      self.start_targets.shape != (len(self.start_states), self.action_dim)
      or not torch.isfinite(self.start_targets).all()
    ):
      raise ValueError("Recovery needs one finite joint target per start state")
    self.simulator = Q1Simulator(
      self.robot,
      num_envs,
      device,
      use_tn=True,
      physics_timestep=self.physics_timestep,
      motor_period=self.motor_period,
      capture_reset=device.startswith("cuda"),
    )
    self.stand_count = torch.zeros(num_envs, dtype=torch.long, device=device)
    self.episode_age = torch.zeros_like(self.stand_count)
    self.support_contacts = torch.zeros((num_envs, 3), dtype=torch.bool, device=device)
    self._geom_roles = self._contact_roles(robot.model)
    if device.startswith("cuda"):
      self._warp_geom_roles = wp.array(self._geom_roles, dtype=wp.int32, device=device)
      self._warp_contacts = wp.zeros(
        (num_envs, self._contact_channels), dtype=wp.int32, device=device
      )

  @torch.no_grad()
  def reset(self, ids: Tensor, start_indices: Tensor) -> tuple[Tensor, Tensor]:
    self.simulator.reset(ids, self.start_states[start_indices], self.randomize)
    # Retain the command from a captured transition; static starts hold their pose.
    target = self.simulator.qpos[ids, 7:29]
    if self.start_targets is not None:
      lower, upper = self.robot.joint_limits.unbind(dim=-1)
      target = self.start_targets[start_indices].clamp(lower, upper)
    zero = (
      self.robot.default_q
      + self.simulator.context[ids, self.robot.context_layout.motor_offset]
    )
    self.simulator.last_action[ids] = (target - zero) / self.simulator.action_scale
    self.stand_count[ids] = 0
    self.episode_age[ids] = 0
    # CUDA does not rebuild contacts for reset worlds until the first step.
    self.support_contacts[ids] = False
    return self.observations()

  @torch.no_grad()
  def observations(self) -> tuple[Tensor, Tensor]:
    return self._observations(self.simulator.state())

  def _observations(self, state: Tensor) -> tuple[Tensor, Tensor]:
    actor = self.robot.observation(state, self.simulator.context)
    body_rotation = quat_inverse(normalize_quat(state[:, 3:7]))
    local_velocity = quat_apply(body_rotation, state[:, 29:32])
    critic = torch.cat(
      (
        actor,
        state[:, 2:3] / self.nominal_height,
        local_velocity,
        self.support_contacts.to(state.dtype),
        self.stand_count[:, None] / self.stand_steps,
        self.episode_age[:, None] / self.episode_steps,
      ),
      dim=-1,
    )
    return actor, critic

  _contact_roles = staticmethod(_find_geom_roles)

  def _active_contacts(self) -> Tensor:
    """Foot support means an active MuJoCo floor constraint, not a force sensor."""
    if self.device.startswith("cuda"):
      data = self.simulator.warp_data
      with wp.ScopedStream(
        wp.stream_from_torch(torch.cuda.current_stream(self.device))
      ):
        self._warp_contacts.zero_()
        wp.launch(
          _accumulate_floor_contacts,
          dim=data.naconmax,
          inputs=[
            data.contact.geom,
            data.contact.worldid,
            data.contact.efc_address,
            data.nacon,
            self._warp_geom_roles,
          ],
          outputs=[self._warp_contacts],
          device=self.device,
        )
      return wp.to_torch(self._warp_contacts).bool()
    contacts = np.zeros((self.num_envs, self._contact_channels), dtype=np.bool_)
    for world, data in enumerate(self.simulator.cpu_data):
      for contact in data.contact:
        if contact.efc_address < 0 or min(contact.geom) < 0:
          continue
        first, second = self._geom_roles[contact.geom]
        if first == 0 and second > 0:
          contacts[world, second - 1] = True
        elif second == 0 and first > 0:
          contacts[world, first - 1] = True
    return torch.from_numpy(contacts)

  def _actuator_target(self, previous_target: Tensor, action: Tensor) -> Tensor:
    # Integrate a bounded joint-target change at 50 Hz. A zero output holds
    # the previous target and retains the position-restoring part of the PD.
    lower, upper = self.robot.joint_limits.unbind(dim=-1)
    return (previous_target + TARGET_STEP_RAD * action.tanh()).clamp(lower, upper)

  def _stand_potential(self, state: Tensor) -> Tensor:
    height = (state[:, 2] / self.nominal_height).clamp(0, 1)
    upright = 1 - 2 * normalize_quat(state[:, 3:7])[:, 1:3].square().sum(-1)
    return height * (0.75 + 0.25 * upright.clamp(0, 1))

  def _is_standing(self, state: Tensor) -> Tensor:
    quaternion = normalize_quat(state[:, 3:7])
    upright_cos = 1 - 2 * quaternion[:, 1:3].square().sum(-1)
    height = state[:, 2] / self.nominal_height
    return (
      (height >= 0.83)
      & (height <= 1.15)
      & (upright_cos >= 0.94)
      & (state[:, 29:32].norm(dim=-1) <= 0.18)
      & (state[:, 32:35].norm(dim=-1) <= 0.40)
      & (state[:, 35:57].abs().amax(dim=-1) <= 0.8)
      & self.support_contacts[:, :2].all(dim=-1)
      & ~self.support_contacts[:, 2]
    )

  @torch.no_grad()
  def step(self, action: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Apply one 50 Hz step and return observations, reward, success and timeout."""
    if action.shape != (self.num_envs, self.action_dim):
      raise ValueError("Recovery action batch does not match the Q1 worlds/joints")
    state = self.simulator.state()
    zero = (
      self.robot.default_q
      + self.simulator.context[:, self.robot.context_layout.motor_offset]
    )
    previous_target = zero + self.simulator.action_scale * self.simulator.last_action
    target = self._actuator_target(previous_target, action)
    demand = (target - zero) / self.simulator.action_scale
    target_change = (demand - self.simulator.last_action).square().mean(dim=-1)
    next_state = self.simulator.step(demand)
    self.support_contacts.copy_(self._active_contacts())
    standing = self._is_standing(next_state)
    self.episode_age += 1
    self.stand_count = torch.where(standing, self.stand_count + 1, 0)
    success = self.stand_count >= self.stand_steps
    timeout = (self.episode_age >= self.episode_steps) & ~success
    potential = self._stand_potential(next_state)
    effort = (target - state[:, 7:29]).square().mean(dim=-1)
    supported = self.support_contacts[:, :2].all(dim=-1) & ~self.support_contacts[:, 2]
    body_motion = (
      next_state[:, 29:32].square().sum(dim=-1)
      + 0.2 * next_state[:, 32:35].square().sum(dim=-1)
      + 0.05 * next_state[:, 35:57].square().mean(dim=-1)
    ).clamp(max=8.0)
    reward = (
      2.0 * (potential - self._stand_potential(state))
      - 0.008 * (1 - potential)
      - 0.001 * target_change
      - 0.01 * effort
      - 0.01 * potential * body_motion
      + 0.012 * potential * supported
      + 0.03 * standing
      + 3.0 * (self.stand_count == self.stand_steps)
    )
    actor, critic = self._observations(next_state)
    return actor, critic, reward, success, timeout
