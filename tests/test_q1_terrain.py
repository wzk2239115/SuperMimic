from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from supermimic.robot import Q1Robot
from supermimic.terrain_course import Profiles, course, mixed_course, write_scene
from supermimic.terrain_env import TerrainEnv
from supermimic.terrain_task import EXAMPLE, KINDS, Task, compile_task, from_spec
from supermimic.terrain_train import XML, training_lanes


def test_sentence_consumed_in_full():
  assert compile_task(EXAMPLE).skills == KINDS
  assert compile_task("上楼梯、跑下草坡").skills == ("stairs_up", "grass_down")
  for bad in ("不要上楼梯", "上楼梯然后跳过栏杆", ""):
    with pytest.raises(ValueError):
      compile_task(bad)
  with pytest.raises(ValueError):
    from_spec(dict(skills=["grass_up"], run_speed=-1))


def test_course_partitions():
  task = Task(KINDS)
  training = [c for rank in range(8) for c in training_lanes(task, 71, rank, 8, 0)]
  assert all(len(c.sections) == 1 for c in training)
  assert {c.sections[0].kind for c in training} == set(KINDS)
  assert len({c.seed for c in training}) == len(training)
  assert training_lanes(task, 71, 0, 8, 1)[0] != training[0]
  orders = set()
  for seed in range(10_000_071, 10_000_095):
    mix = mixed_course(task, seed)
    order = tuple(s.kind for s in mix.sections)
    assert set(order) == set(KINDS) and len(order) == 4
    orders.add(order)
  assert len(orders) > 1


def test_height_observation_matches_collision_solids(tmp_path: Path):
  c = mixed_course(Task(KINDS), 20261203)
  xml = tmp_path / "physical.xml"
  write_scene(XML, [c], xml)
  robot = Q1Robot(xml)
  model = robot.model
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  profile = Profiles([c], "cpu")
  for i, s in enumerate(c.surfaces):
    x = s.start + 0.42 * (s.end - s.start)
    geom = np.array([-1], dtype=np.int32)
    dist = mujoco.mj_ray(
      model,
      data,
      np.array([x, 0.4, 4.0]),
      np.array([0.0, 0.0, -1.0]),
      None,
      True,
      -1,
      geom,
    )
    assert model.geom(geom.item()).name == f"terrain_0_{i}"
    assert profile.height(
      torch.tensor([0]), torch.tensor([[x]])
    ).item() == pytest.approx(4 - dist, abs=2e-6)
  grass = [s.friction for s in c.surfaces if s.grass]
  assert max(grass) - min(grass) > 0.05


def test_locomotion_gates_and_physical_contacts(tmp_path):
  c = course(Task(KINDS), ["grass_down"], 21)
  scene = tmp_path / "track.xml"
  write_scene(XML, [c], scene)
  env = TerrainEnv(Q1Robot(scene), [c], 1, "cpu", 100)
  env.restart(torch.tensor([0]), training=False)
  observed = False
  for _ in range(10):
    _, _, _, _, _, fell = env.advance(torch.zeros((1, 22)))
    observed |= bool(env._active_contacts()[0, :2].all())
    assert not fell.item()
  assert (
    observed
  )  # Standing on the elevated approach, not the distant background plane.
  seg = c.sections[0]
  env.travel.fill_(seg.end - seg.start)
  env.times.fill_((seg.end - seg.start) / seg.speed / 0.02)
  assert not env.section_pass().item()
  for t in (env.flight, env.left, env.right, env.gait_cycles):
    t.fill_(2)
  assert env.section_pass().item()
  env.times *= 2
  assert not env.section_pass().item()
  env.restart(torch.tensor([0]), training=False)
  assert env.flight.item() == 0 and env.travel.item() == 0 and env.hold.item() == 0
