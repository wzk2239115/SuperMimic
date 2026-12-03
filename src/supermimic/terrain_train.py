"""PPO for a shared, goal-conditioned terrain policy. Launched by terrain_run."""

import argparse
import json
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch

from supermimic.checkpoint import atomic_save
from supermimic.distributed import Distributed
from supermimic.recovery_ppo import ActorCritic, RolloutBatch, compute_gae, update_ppo
from supermimic.recovery_train import init_device
from supermimic.robot import Q1Robot
from supermimic.terrain_course import course, write_scene
from supermimic.terrain_env import TerrainEnv
from supermimic.terrain_task import from_spec

XML = Path(__file__).resolve().parents[2] / "assets/q1_v3/xml/q1_v3_mc.xml"


def policy(env, device):
  return ActorCritic(env.obs_dim, env.obs_dim, env.action_dim, hidden=192).to(device)


@torch.no_grad()
def rollout(env, model, obs, steps):
  records = []
  stats = torch.zeros(4, device=env.device)
  for _ in range(steps):
    action, logp, value = model.act(obs, obs)
    nxt, reward, terminal, done, passed, fallen = env.advance(action)
    records.append((obs, action, logp, value, model.value(nxt), reward, terminal, done))
    stats += torch.stack((done.sum(), passed.sum(), fallen.sum(), reward.sum()))
    ids = done.nonzero(as_tuple=True)[0]
    obs = env.restart(ids) if len(ids) else nxt
  ob, actions, logp, values, nv, rewards, term, ends = map(
    torch.stack, zip(*records, strict=True)
  )
  adv, ret = compute_gae(rewards, values, nv, ends, term)
  return RolloutBatch(ob, ob, actions, logp, values, adv, ret), obs, stats


def training_lanes(task, seed, rank, world_size, block):
  import numpy as np

  skills = (
    (task.skills[rank % len(task.skills)],)
    if world_size >= len(task.skills)
    else task.skills
  )
  lanes = []
  for j, kind in enumerate(skills):
    for i, difficulty in enumerate((0.2, 0.52, 0.82, 1.0, 1.0, 1.0)):
      draw = np.random.SeedSequence([seed, 0, rank, block, j, i]).generate_state(
        1, dtype=np.uint64
      )
      lanes.append(course(task, [kind], int(draw[0]), difficulty))
  return lanes


def training_env(task, recipe, run, group, device, block):
  lanes = training_lanes(task, recipe["seed"], group.rank, group.world_size, block)
  directory = run / f"rank-{group.rank}"
  directory.mkdir(exist_ok=True)
  (directory / f"training-routes-{block:04d}.json").write_text(
    json.dumps([asdict(c) for c in lanes])
  )
  with tempfile.TemporaryDirectory() as tmp:
    scene = Path(tmp) / "train.xml"
    write_scene(XML, lanes, scene)
    robot = Q1Robot(scene)
  return TerrainEnv(robot, lanes, recipe["worlds_per_rank"], device, 720)


def train(run, recipe, group, device):
  task = from_spec(recipe["task"])
  seed = recipe["seed"]
  torch.manual_seed(seed + group.rank)
  checkpoint = run / "policy.pt"
  saved = (
    torch.load(checkpoint, map_location=device, weights_only=True)
    if checkpoint.exists()
    else None
  )
  if saved and saved["recipe"] != recipe:
    raise ValueError("Checkpoint belongs to a different task or budget")
  iteration = saved["update"] if saved else 0
  elapsed = saved["training_seconds"] if saved else 0.0
  block = iteration // 200
  env = training_env(task, recipe, run, group, device, block)
  model = policy(env, device)
  # A new policy needs to try joint targets well away from nominal standing.
  with torch.no_grad():
    model.log_std.fill_(-0.45)
  opt = torch.optim.Adam(model.parameters(), lr=3e-4)
  if saved:
    model.load_state_dict(saved["model"])
    opt.load_state_dict(saved["optimizer"])
    torch.manual_seed(seed + group.rank + iteration * 97)
  group.broadcast_parameters([model])
  ids = torch.arange(env.num_envs, device=device)
  obs = env.restart(ids)
  begin = time.monotonic()
  while True:
    if iteration // 200 != block:
      block = iteration // 200
      del env
      env = training_env(task, recipe, run, group, device, block)
      obs = env.restart(ids)
    iteration += 1
    batch, obs, stats = rollout(env, model, obs, recipe["rollout_steps"])
    metrics = update_ppo(model, opt, batch, group, epochs=3, minibatches=4)
    group.sum_(stats)
    seconds = elapsed + time.monotonic() - begin
    steps = iteration * env.num_envs * recipe["rollout_steps"] * group.world_size
    stop = group.any(
      group.main
      and (seconds >= recipe["hours"] * 3600 or iteration >= recipe["max_updates"])
    )
    if group.main and (iteration == 1 or iteration % 10 == 0 or stop):
      values = stats.tolist()
      print(
        json.dumps(
          dict(
            update=iteration,
            env_steps=steps,
            seconds=round(seconds, 1),
            completed=int(values[0]),
            passed=int(values[1]),
            falls=int(values[2]),
            mean_reward=values[3]
            / (env.num_envs * recipe["rollout_steps"] * group.world_size),
            **metrics,
          )
        ),
        flush=True,
      )
    if group.main and (iteration == 1 or iteration % 50 == 0 or stop):
      atomic_save(
        dict(
          model=model.state_dict(),
          optimizer=opt.state_dict(),
          recipe=recipe,
          update=iteration,
          training_seconds=seconds,
          completed=stop,
        ),
        checkpoint,
      )
    if stop:
      return


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("run", type=Path)
  args = p.parse_args()
  recipe = json.loads((args.run / "recipe.json").read_text())
  group = Distributed.from_environment(validation_mode="per_update")
  if group.world_size != recipe["ranks"]:
    raise ValueError("torchrun world size differs from requested rank count")
  torch.set_num_threads(1)
  device = init_device(recipe["device"], group)
  group.initialize(device)
  try:
    train(args.run, recipe, group, device)
  finally:
    group.shutdown()


if __name__ == "__main__":
  main()
