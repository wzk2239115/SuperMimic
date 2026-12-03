"""Goal-conditioned Q1 locomotion with an ideal local terrain scan in simulation."""

import torch
import warp as wp

from supermimic.recovery_env import RecoveryEnv
from supermimic.recovery_starts import RecoveryStarts
from supermimic.robot import normalize_quat
from supermimic.terrain_course import HALF_WIDTH, LANE_SPACING, Profiles


class TerrainEnv(RecoveryEnv):
  def __init__(self, robot, lanes, count, device, horizon):
    state = torch.zeros(1, robot.state_dim)
    state[0, :29] = torch.from_numpy(robot.model.qpos0.copy())
    starts = RecoveryStarts(state, ("stand",), torch.zeros(1, dtype=torch.long))
    super().__init__(robot, starts, count, device, horizon, min(50, horizon))
    # All track boxes are world geoms. Treat them exactly like the plane in contact accounting.
    self._geom_roles[robot.model.geom_bodyid == 0] = 0
    if device.startswith("cuda"):
      self._warp_geom_roles = wp.array(self._geom_roles, dtype=wp.int32, device=device)
    self.lanes = lanes
    self.map = Profiles(lanes, device)
    self.lane = torch.zeros(count, device=device, dtype=torch.long)
    self.hold = torch.zeros_like(self.lane)
    self.dx = torch.tensor(
      [0.0, 0.12, 0.26, 0.42, 0.62, 0.85], device=device
    ).repeat_interleave(3)
    self.dy = torch.tensor([-0.14, 0.0, 0.14], device=device).repeat(6)
    self.obs_dim = robot.obs_dim + len(self.dx) + 4
    shape = (count, len(lanes[0].sections))
    self.times = torch.zeros(shape, device=device)
    self.travel = torch.zeros_like(self.times)
    self.flight = torch.zeros_like(self.times)
    self.left = torch.zeros_like(self.times)
    self.right = torch.zeros_like(self.times)
    self.gait_cycles = torch.zeros_like(self.times)
    self.last_single = torch.zeros_like(self.times)
    self.fault = torch.zeros_like(self.lane, dtype=torch.bool)

  @torch.no_grad()
  def restart(self, ids, lane=None, training=True):
    self.lane[ids] = (
      torch.randint(len(self.lanes), (len(ids),), device=self.device)
      if lane is None
      else lane
    )
    state = self.start_states[:1].repeat(len(ids), 1)
    offset = (
      (torch.rand((len(ids), 3), device=self.device) - 0.5)
      if training
      else state.new_zeros((len(ids), 3))
    )
    state[:, 0] = 0.4 * offset[:, 0]
    state[:, 1] = LANE_SPACING * self.lane[ids] + 0.24 * offset[:, 1]
    yaw = 0.24 * offset[:, 2]
    state[:, 3] = (yaw / 2).cos()
    state[:, 6] = (yaw / 2).sin()
    self.simulator.reset(ids, state, randomize=False)
    self.episode_age[ids] = self.hold[ids] = 0
    self.fault[ids] = False
    for t in (
      self.times,
      self.travel,
      self.flight,
      self.left,
      self.right,
      self.gait_cycles,
      self.last_single,
    ):
      t[ids] = 0
    return self.observe()

  def _command(self, x):
    lane = self.lane
    # Anticipate the upcoming terrain across the short flat approaches.
    idx = (x[:, None] >= self.map.end[lane]).sum(1).clamp_max(self.times.shape[1] - 1)
    distance = self.map.finish[lane] - x
    target = self.map.speed[lane, idx].minimum((distance * 2.4).clamp_min(-0.35))
    return target, distance

  def observe(self):
    sim = self.simulator
    state = sim.state()
    q = normalize_quat(state[:, 3:7])
    yaw = torch.atan2(
      2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
      1 - 2 * (q[:, 2].square() + q[:, 3].square()),
    )
    cos, sin = yaw.cos(), yaw.sin()
    x, y, z = state[:, :3].unbind(1)
    lateral = y - self.lane * LANE_SPACING
    xx = x[:, None] + cos[:, None] * self.dx - sin[:, None] * self.dy
    yy = lateral[:, None] + sin[:, None] * self.dx + cos[:, None] * self.dy
    heights = self.map.height(self.lane, xx).masked_fill(yy.abs() > HALF_WIDTH, -5)
    scan = (heights - z[:, None] + self.nominal_height).clamp(-0.5, 0.5)
    speed, distance = self._command(x)
    command = torch.stack(
      (speed * cos, -speed * sin, -lateral, distance.clamp(-1, 1)), dim=1
    )
    proprio = self.robot.observation(state, sim.context)
    proprio[:, 22:44] *= 0.08  # joint rates in rad/s
    proprio[:, 44:47] *= 0.25  # body gyro
    return torch.cat((proprio, scan, command), dim=1)

  def section_pass(self):
    lane = self.lane
    length = self.map.end[lane] - self.map.begin[lane]
    speed = self.travel / self.times.clamp_min(1) / self.simulator.dt
    gait = (
      (self.flight >= 2)
      & (self.gait_cycles >= 2)
      & (self.left >= 2)
      & (self.right >= 2)
    )
    # Include both boundary steps in the distance accounting below.
    target = self.map.speed[lane]
    return (
      (self.travel >= length - 0.005)
      & (speed >= target * 0.72)
      & (speed <= target * 1.45)
      & (gait | ~self.map.running[lane])
    )

  @torch.no_grad()
  def advance(self, action):
    sim = self.simulator
    prev_x = sim.qpos[:, 0].clone()
    prev_action = sim.last_action.clone()
    speed, _ = self._command(prev_x)
    lower, upper = self.robot.joint_limits.unbind(1)
    targets = (self.robot.default_q + sim.action_scale * action.clamp(-3, 3)).clamp(
      lower, upper
    )
    state = sim.step((targets - self.robot.default_q) / sim.action_scale)
    contacts = self._active_contacts()
    x, y, z = state[:, :3].unbind(1)
    q = normalize_quat(state[:, 3:7])
    up = 1 - 2 * q[:, 1:3].square().sum(1)
    lateral = y - self.lane * LANE_SPACING
    height = z - self.map.height(self.lane, x[:, None]).squeeze(1)
    self.episode_age += 1
    # Detect implicit MuJoCo resets as well as physical falls.
    if self.device == "cpu":
      simtime = x.new_tensor([d.time for d in sim.cpu_data])
      self.fault |= torch.tensor(
        [bool(d.warning.number.any()) for d in sim.cpu_data], device=self.device
      )
    else:
      simtime = wp.to_torch(sim.warp_data.time).reshape(-1)
    self.fault |= (simtime - self.episode_age * sim.dt).abs() > 0.012
    fallen = (
      (up < 0.56)
      | (height < 0.23)
      | contacts[:, 2]
      | (lateral.abs() > HALF_WIDTH - 0.10)
      | (x < -0.7)
      | self.fault
    )
    diff = x - prev_x
    begin, end = self.map.begin[self.lane], self.map.end[self.lane]
    inside = (x[:, None] >= begin) & (x[:, None] < end)
    self.times += inside
    self.travel += x[:, None].maximum(begin).minimum(end) - prev_x[:, None].maximum(
      begin
    ).minimum(end)
    left, right = contacts[:, 0], contacts[:, 1]
    airborne = ~left & ~right
    self.left += inside & (left & ~right)[:, None]
    self.right += inside & (right & ~left)[:, None]
    self.flight += inside & airborne[:, None]
    single = (left.long() - right.long())[:, None]
    self.gait_cycles += inside & (single * self.last_single < 0)
    self.last_single = torch.where(inside & (single != 0), single, self.last_single)
    distance = self.map.finish[self.lane] - x
    at_goal = (
      (distance.abs() < 0.13)
      & (up > 0.91)
      & (height > 0.32)
      & (state[:, 29:32].norm(dim=1) < 0.17)
      & left
      & right
    )
    self.hold = torch.where(at_goal, self.hold + 1, 0)
    arrived = self.hold >= 50
    passed = arrived & self.section_pass().all(1) & ~fallen
    terminal = fallen | arrived
    timeout = self.episode_age >= self.episode_steps
    vx = diff / sim.dt
    running = (inside & self.map.running[self.lane]).any(1)
    progress = (self.map.finish[self.lane] - prev_x).abs() - distance.abs()
    rewarded_progress = progress.clamp_min(-0.05).minimum(sim.dt * (speed.abs() + 0.15))
    reward = (
      1.5 * torch.exp(-((vx - speed) / 0.45).square())
      + 1.7 * rewarded_progress / 0.04
      + 0.35 * up
      - 0.5 * lateral.square()
      - 0.12 * state[:, 30].square().clamp_max(4)
      - 0.025 * (sim.last_action - prev_action).square().mean(1)
      + 0.15 * (airborne & running & (vx > 0.4))
      + at_goal * 1.5
      + passed * 12.0
      - fallen * 8.0
    )
    return self.observe(), reward, terminal, terminal | timeout, passed, fallen
