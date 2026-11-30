"""Offline Q1 motion tokenizer using UniAct's FSQ levels and temporal stride."""

import argparse
import hashlib
import json
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from supermimic.data import load_q1_qpos
from supermimic.robot import Q1Robot

LEVELS = (8, 8, 8, 6, 5)
CAPACITY = math.prod(LEVELS)
WINDOW = 64
POSE_DIM = 26
FORMAT = "q1-fsq-v1"
XML = Path("assets/q1_v3/xml/q1_v3_mc.xml")


@contextmanager
def new_output(path: Path) -> Iterator[BinaryIO]:
  """Publish a complete file and refuse to replace an existing result."""
  with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as stream:
    yield stream
    stream.flush()
    os.fsync(stream.fileno())
    os.link(stream.name, path)


class Q1Tokenizer(nn.Module):
  def __init__(self):
    super().__init__()
    self.encoder = nn.Sequential(
      nn.Conv1d(POSE_DIM, 128, 5, padding=2),
      nn.SiLU(),
      nn.Conv1d(128, 128, 4, stride=2, padding=1),
      nn.SiLU(),
      nn.Conv1d(128, len(LEVELS), 3, padding=1),
    )
    self.decoder = nn.Sequential(
      nn.Conv1d(len(LEVELS), 128, 3, padding=1),
      nn.SiLU(),
      nn.ConvTranspose1d(128, 128, 4, stride=2, padding=1),
      nn.SiLU(),
      nn.Conv1d(128, POSE_DIM, 5, padding=2),
    )
    self.register_buffer("center", torch.zeros(POSE_DIM))
    self.register_buffer("scale", torch.ones(POSE_DIM))
    self.register_buffer("levels", torch.tensor(LEVELS))
    self.register_buffer(
      "bases", torch.tensor([math.prod(LEVELS[:i]) for i in range(len(LEVELS))])
    )

  def quantize(self, x: Tensor) -> tuple[Tensor, Tensor]:
    latent = self.encoder(x.transpose(1, 2)).transpose(1, 2)
    # Keep the hard grid in the forward pass and the smooth gradient in training.
    half_range = self.levels // 2
    offset = (self.levels % 2 == 0).to(latent.dtype) * 0.5
    bound = (self.levels - 1) * 0.5 * 1.001
    soft = torch.tanh(latent + torch.atanh(offset / bound)) * bound - offset
    rounded = soft.round()
    codes = (rounded + (soft - soft.detach())) / half_range
    ids = ((rounded.detach().long() + half_range) * self.bases).sum(dim=-1)
    return codes, ids

  def decode_codes(self, codes: Tensor) -> Tensor:
    return self.decoder(codes.transpose(1, 2)).transpose(1, 2)

  def decode(self, ids: Tensor) -> Tensor:
    digits = (ids.unsqueeze(-1) // self.bases) % self.levels
    half_range = self.levels // 2
    return self.decode_codes((digits - half_range) / half_range)


def split_motion(qpos: np.ndarray) -> tuple[Tensor, np.ndarray]:
  # Factor the root quaternion into a world-Z twist and a local tilt.
  w, x, y, z = qpos[:, 3:7].T
  tilt_w = np.hypot(w, z)
  regular = tilt_w > 1e-8
  heading_w = np.divide(w, tilt_w, out=np.ones_like(w), where=regular)
  heading_z = np.divide(z, tilt_w, out=np.zeros_like(z), where=regular)
  tilt_x = heading_w * x + heading_z * y
  tilt_y = heading_w * y - heading_z * x
  pose = np.column_stack((qpos[:, 2], tilt_w, tilt_x, tilt_y, qpos[:, 7:]))
  trajectory = np.column_stack((qpos[:, :2], heading_w, heading_z))
  return torch.from_numpy(pose.astype(np.float32)), trajectory


def merge_motion(pose: np.ndarray, trajectory: np.ndarray) -> np.ndarray:
  tilt = pose[:, 1:4]
  norm = np.linalg.norm(tilt, axis=1, keepdims=True)
  if not np.isfinite(pose).all() or np.any(norm < 1e-6):
    raise ValueError("Tokenizer returned invalid Q1 poses")
  w, x, y = (tilt / norm).T
  planar_x, planar_y, heading_w, heading_z = trajectory.T
  return np.column_stack(
    (
      planar_x,
      planar_y,
      pose[:, 0],
      heading_w * w,
      heading_w * x - heading_z * y,
      heading_w * y + heading_z * x,
      heading_z * w,
      pose[:, 4:],
    )
  )


def train(args: argparse.Namespace) -> None:
  if args.steps < 1 or args.batch_size < 1:
    raise ValueError("--steps and --batch-size must be positive")
  if any(
    not math.isfinite(w) or w < 0
    for w in (args.joint_position_weight, args.joint_velocity_weight)
  ):
    raise ValueError("Joint loss weights must be finite and nonnegative")
  paths = list(dict.fromkeys(path.resolve() for path in args.motions))
  if args.output.resolve() in paths:
    raise ValueError("Output must differ from all input motions")
  torch.manual_seed(args.seed)
  robot = Q1Robot(args.xml)
  clips = [split_motion(load_q1_qpos(path, robot))[0] for path in paths]
  corpus = torch.cat(clips)
  model = Q1Tokenizer().to(args.device)
  model.center.copy_(corpus.mean(dim=0))
  model.scale.copy_(corpus.std(dim=0, unbiased=False).clamp_min(0.005))
  frames = torch.arange(WINDOW)
  lengths = torch.tensor([len(clip) for clip in clips])
  limits = lengths.cumsum(0)
  starts = limits - lengths
  last_window = (lengths - WINDOW).clamp_min(0)
  optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
  for step in range(1, args.steps + 1):
    clip_ids = torch.randint(len(clips), (args.batch_size,))
    start = (torch.rand(args.batch_size) * (last_window[clip_ids] + 1)).long()
    indices = (start[:, None] + frames).minimum(lengths[clip_ids, None] - 1)
    batch = corpus[starts[clip_ids, None] + indices].to(args.device)
    target = (batch - model.center) / model.scale
    codes, ids = model.quantize(target)
    reconstructed = model.decode_codes(codes)
    loss = F.mse_loss(reconstructed, target)
    loss = loss + 0.25 * F.mse_loss(reconstructed.diff(dim=1), target.diff(dim=1))
    if args.joint_position_weight or args.joint_velocity_weight:
      joint_error = (reconstructed[..., 4:] - target[..., 4:]) * model.scale[4:]
      joint_velocity_error = joint_error.diff(dim=1) * 50.0
      loss = (
        loss
        + args.joint_position_weight * joint_error.square().mean()
        + args.joint_velocity_weight * joint_velocity_error.square().mean()
      )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step == 1 or step % 100 == 0 or step == args.steps:
      print(
        json.dumps(
          {
            "step": step,
            "loss": loss.item(),
            "unique_ids_in_batch": ids.unique().numel(),
          }
        ),
        flush=True,
      )
  with new_output(args.output) as stream:
    torch.save(
      {
        "format": FORMAT,
        "joint_names": list(robot.joint_names),
        "model": model.cpu().state_dict(),
      },
      stream,
    )


def load_model(args: argparse.Namespace) -> tuple[Q1Tokenizer, Q1Robot, str]:
  robot = Q1Robot(args.xml)
  with args.model.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stream.seek(0)
    checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
  if checkpoint["format"] != FORMAT or checkpoint["joint_names"] != list(
    robot.joint_names
  ):
    raise ValueError("Tokenizer model does not match the Q1 joint schema")
  model = Q1Tokenizer()
  model.load_state_dict(checkpoint["model"])
  return model.eval().to(args.device), robot, digest


@torch.inference_mode()
def encode(args: argparse.Namespace) -> None:
  model, robot, digest = load_model(args)
  qpos = load_q1_qpos(args.input, robot)
  pose, trajectory = split_motion(qpos)
  batch = pose.unsqueeze(0).to(args.device)
  if len(qpos) % 2:
    batch = torch.cat((batch, batch[:, -1:]), dim=1)
  _, ids = model.quantize((batch - model.center) / model.scale)
  with new_output(args.output) as stream:
    np.savez_compressed(
      stream,
      token_ids=ids[0].cpu().numpy(),
      frame_count=len(qpos),
      trajectory=trajectory,
      model_sha256=digest,
    )
  print(
    json.dumps(
      {
        "frames": len(qpos),
        "tokens": ids.numel(),
        "unique_ids": ids.unique().numel(),
        "capacity": CAPACITY,
      }
    )
  )


@torch.inference_mode()
def decode(args: argparse.Namespace) -> None:
  model, robot, digest = load_model(args)
  with np.load(args.input, allow_pickle=False) as data:
    if str(data["model_sha256"].item()) != digest:
      raise ValueError("Tokens must be decoded with their original tokenizer model")
    ids = data["token_ids"]
    frame_count = int(data["frame_count"].item())
    trajectory = data["trajectory"]
  if (
    frame_count < 20
    or ids.shape != ((frame_count + 1) // 2,)
    or not np.issubdtype(ids.dtype, np.integer)
    or np.any((ids < 0) | (ids >= CAPACITY))
    or trajectory.shape != (frame_count, 4)
    or not np.issubdtype(trajectory.dtype, np.floating)
    or not np.isfinite(trajectory).all()
    or not np.allclose(np.linalg.norm(trajectory[:, 2:], axis=1), 1, atol=1e-6)
  ):
    raise ValueError("Invalid Q1 motion token archive")
  batch = model.decode(
    torch.from_numpy(ids.astype(np.int64)).unsqueeze(0).to(args.device)
  )
  pose = (batch[0, :frame_count] * model.scale + model.center).cpu().numpy()
  qpos = merge_motion(pose, trajectory)
  with new_output(args.output) as stream:
    np.savez_compressed(
      stream,
      qpos=qpos,
      robot_name="q1_v3",
      root_quat_order="wxyz",
      fps=50.0,
      robot_joint_names=np.array(robot.joint_names),
    )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="operation", required=True)
  training = commands.add_parser("train")
  training.add_argument("motions", type=Path, nargs="+")
  training.add_argument("--steps", type=int, default=1000)
  training.add_argument("--batch-size", type=int, default=64)
  training.add_argument("--seed", type=int, default=0)
  training.add_argument(
    "--joint-position-weight",
    type=float,
    default=0.0,
    help="Extra joint reconstruction loss in radians",
  )
  training.add_argument(
    "--joint-velocity-weight",
    type=float,
    default=0.0,
    help="Extra joint velocity reconstruction loss in radians per second",
  )
  for name in ("encode", "decode"):
    command = commands.add_parser(name)
    command.add_argument("--model", type=Path, required=True)
    command.add_argument("--input", type=Path, required=True)
  for command in commands.choices.values():
    command.add_argument("--device", default="cpu")
    command.add_argument("--xml", type=Path, default=XML)
    command.add_argument("--output", type=Path, required=True, help="New output file")
  args = parser.parse_args()
  if args.output.exists():
    parser.error(f"Output already exists: {args.output}")
  {"train": train, "encode": encode, "decode": decode}[args.operation](args)
