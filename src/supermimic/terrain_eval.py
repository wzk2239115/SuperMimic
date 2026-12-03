"""One deterministic attempt from the start of each new mixed course in native MuJoCo."""

import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from supermimic.robot import Q1Robot
from supermimic.terrain_course import mixed_course, write_scene
from supermimic.terrain_env import TerrainEnv
from supermimic.terrain_task import from_spec
from supermimic.terrain_train import XML, policy


def route_gif(path, course, frames, parents):
  images = []
  for pts in frames:
    image = Image.new("RGB", (620, 250), "#f5f7fa")
    draw = ImageDraw.Draw(image)
    center = np.clip(pts[1, 0], 0.6, max(0.6, course.finish - 0.6))

    def sx(x, origin=center):
      return int(230 + (x - origin) * 155)

    def sz(z, origin=pts[1, 2]):
      return int(155 - (z - origin + 0.42) * 155)

    for s in course.surfaces:
      z2 = s.z + (s.end - s.start) * s.grade
      draw.polygon(
        [
          (sx(s.start), sz(s.z)),
          (sx(s.end), sz(z2)),
          (sx(s.end), 250),
          (sx(s.start), 250),
        ],
        fill="#71936b" if s.grass else "#99a4ac",
      )
    for b in range(2, len(pts)):
      a = parents[b]
      draw.line(
        (sx(pts[a, 0]), sz(pts[a, 2]), sx(pts[b, 0]), sz(pts[b, 2])),
        fill="#203e60",
        width=3,
      )
    draw.text(
      (10, 8), f"Q1   {pts[1, 0]:.2f} m / {course.finish:.2f} m", fill="#203e60"
    )
    images.append(image)
  images[0].save(path, save_all=True, append_images=images[1:], duration=100, loop=0)


@torch.inference_mode()
def evaluate_one(job):
  run, index = job
  torch.set_num_threads(1)
  saved = torch.load(run / "policy.pt", map_location="cpu", weights_only=True)
  task = from_spec(saved["recipe"]["task"])
  seed = saved["recipe"]["seed"] + 10_000_000 + index
  c = mixed_course(task, seed)
  with tempfile.TemporaryDirectory() as tmp:
    scene = Path(tmp) / "test.xml"
    write_scene(XML, [c], scene)
    robot = Q1Robot(scene)
  # Generous budget for this route's length; no reset between its segments.
  horizon = int(50 * (10 + 3 * c.finish / min(task.stairs_speed, task.run_speed)))
  env = TerrainEnv(robot, [c], 1, "cpu", horizon)
  model = policy(env, "cpu")
  model.load_state_dict(saved["model"])
  model.eval()
  obs = env.restart(torch.tensor([0]), torch.tensor([0]), training=False)
  live = env.simulator.cpu_data[0]
  frames = [live.xpos.copy()] if index == 0 else []
  for tick in range(1, horizon + 1):
    obs, _, _, done, won, fell = env.advance(model.deterministic(obs))
    if index == 0 and tick % 5 == 0:
      frames.append(live.xpos.copy())
    if done.item():
      break
  if frames:
    route_gif(run / "mixed-route-000.gif", c, frames, robot.model.body_parentid)
  sections = []
  for i, s in enumerate(c.sections):
    ticks = int(env.times[0, i])
    sections.append(
      dict(
        kind=s.kind,
        passed=bool(env.section_pass()[0, i]),
        target_m_s=s.speed,
        mean_m_s=float(env.travel[0, i]) / (max(1, ticks) * 0.02),
        measured_ticks=ticks,
        airborne_ticks=int(env.flight[0, i]),
        support_switches=int(env.gait_cycles[0, i]),
      )
    )
  failure = (
    "numerical_reset"
    if env.fault.item()
    else "fall_or_left_course"
    if fell.item()
    else "section_criteria"
    if env.hold.item() >= 50
    else "time_limit"
  )
  return dict(
    route=asdict(c),
    steps=tick,
    success=bool(won.item()),
    failure=None if won.item() else failure,
    stop_hold_steps=int(env.hold.item()),
    end_x=float(env.simulator.qpos[0, 0]),
    sections=sections,
  )


def evaluate(run, workers):
  import multiprocessing
  from concurrent.futures import ProcessPoolExecutor

  recipe = json.loads((run / "recipe.json").read_text())
  jobs = [(run, i) for i in range(recipe["test_routes"])]
  if workers == 1:
    results = list(map(evaluate_one, jobs))
  else:
    with ProcessPoolExecutor(
      min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
      results = list(pool.map(evaluate_one, jobs))
  passed = sum(r["success"] for r in results)
  report = dict(
    evaluated=len(results),
    passed=passed,
    success_rate=passed / len(results),
    required_rate=recipe["required_rate"],
    accepted=passed / len(results) >= recipe["required_rate"],
    checkpoint="policy.pt",
    checkpoint_sha256=hashlib.sha256((run / "policy.pt").read_bytes()).hexdigest(),
    episodes=results,
  )
  from supermimic.terrain_run import save_json

  save_json(run / "mixed-test.json", report)
  print(
    "独立混合路线验收",
    json.dumps({k: v for k, v in report.items() if k != "episodes"}),
    flush=True,
  )
