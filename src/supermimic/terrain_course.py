"""Procedural Q1 courses. Collision solids and sensed heights use the same profile."""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from supermimic.terrain_task import Task

HALF_WIDTH = 0.72
LANE_SPACING = 2.5


@dataclass(frozen=True)
class Surface:
  start: float
  end: float
  z: float  # top at the left edge
  grade: float
  friction: float
  grass: bool = False


@dataclass(frozen=True)
class Section:
  kind: str
  start: float
  end: float
  speed: float


@dataclass(frozen=True)
class Course:
  seed: int
  surfaces: list[Surface]
  sections: list[Section]
  finish: float


def course(task: Task, kinds, seed, difficulty=1.0):
  rng = np.random.default_rng(seed)
  x, z = -1.5, 0.0
  surfaces, sections = [], []

  def add(length, grade=0.0, friction=0.85, grass=False):
    nonlocal x, z
    surfaces.append(Surface(x, x + length, z, grade, friction, grass))
    x += length
    z += grade * length

  add(2.15)
  for kind in kinds:
    start = x
    sign = 1 if kind.endswith("_up") else -1
    grass = kind.startswith("grass")
    if grass:
      grade = sign * difficulty * rng.uniform(0.07, 0.21)
      for _ in range(4):
        add(
          rng.uniform(0.48, 0.82),
          grade * rng.uniform(0.65, 1.35),
          rng.uniform(0.46, 0.91),
          True,
        )
    else:
      rise = sign * difficulty * rng.uniform(0.035, 0.085)
      tread = rng.uniform(0.21, 0.34)
      for _ in range(int(rng.integers(3, 7))):
        z += rise * rng.uniform(0.90, 1.10)
        add(tread, friction=rng.uniform(0.67, 0.96))
    speed = task.run_speed if grass else task.stairs_speed
    sections.append(Section(kind, start, x, speed))
    add(rng.uniform(0.70, 1.05))
  finish = x - 0.18
  add(1.4)
  return Course(seed, surfaces, sections, finish)


def mixed_course(task, seed):
  order = list(np.random.default_rng(seed).permutation(task.skills))
  if len(order) == 1:
    order *= 2
  return course(task, order, seed)


def write_scene(base: Path, lanes, path: Path):
  tree = ET.parse(base)
  root = tree.getroot()
  compiler = root.find("compiler")
  compiler.set("meshdir", str((base.parent / compiler.get("meshdir", "")).resolve()))
  floor = root.find(".//worldbody/geom[@name='floor']")
  floor.set("pos", "0 0 -5")
  world = next(w for w in root.findall("worldbody") if floor in list(w))
  for lane, c in enumerate(lanes):
    for i, s in enumerate(c.surfaces):
      # Top endpoints, including those on sloped boxes, coincide with height observations.
      angle = math.atan(s.grade)
      half_length = (s.end - s.start) / (2 * math.cos(angle))
      thickness = 0.10
      mid_x = (s.start + s.end) / 2 + thickness * math.sin(angle)
      mid_z = s.z + 0.5 * (s.end - s.start) * s.grade - thickness * math.cos(angle)
      ET.SubElement(
        world,
        "geom",
        name=f"terrain_{lane}_{i}",
        type="box",
        pos=f"{mid_x} {lane * LANE_SPACING} {mid_z}",
        euler=f"0 {-angle} 0",
        size=f"{half_length} {HALF_WIDTH} {thickness}",
        contype="1",
        conaffinity="0",
        priority="2",
        condim="3",
        friction=f"{s.friction} 0.005 0.0001",
        solref="0.026 1" if s.grass else "0.012 1",
        rgba="0.27 0.48 0.20 1" if s.grass else "0.55 0.54 0.52 1",
      )
  tree.write(path, encoding="utf-8")


class Profiles:
  """Batched surface lookup in the same lane as each Q1 world."""

  def __init__(self, lanes, device):
    def table(rows):
      return torch.tensor(rows, device=device, dtype=torch.float32)

    n = max(len(c.surfaces) for c in lanes)
    padded = [c.surfaces + [c.surfaces[-1]] * (n - len(c.surfaces)) for c in lanes]
    self.ends = table([[s.end for s in row] for row in padded])
    self.starts = table([[s.start for s in row] for row in padded])
    self.z = table([[s.z for s in row] for row in padded])
    self.grade = table([[s.grade for s in row] for row in padded])
    self.finish = table([c.finish for c in lanes])
    # Training lanes have one section each; mixed evaluation lanes share their section count.
    self.begin = table([[s.start for s in c.sections] for c in lanes])
    self.end = table([[s.end for s in c.sections] for c in lanes])
    self.speed = table([[s.speed for s in c.sections] for c in lanes])
    self.running = torch.tensor(
      [[s.kind.startswith("grass") for s in c.sections] for c in lanes], device=device
    )

  def height(self, lanes, x):
    idx = torch.searchsorted(self.ends[lanes], x.contiguous(), right=True).clamp_max(
      self.ends.shape[1] - 1
    )
    rows = lanes[:, None]
    return self.z[rows, idx] + self.grade[rows, idx] * (x - self.starts[rows, idx])
