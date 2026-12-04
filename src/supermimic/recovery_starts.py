"""Load named Q1 recovery starts in the simulator's physical state layout."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from supermimic.robot import Q1Robot, quat_apply


class RecoveryAssetMismatch(ValueError):
  """The pose bank and freshly loaded model have different asset fingerprints."""


@dataclass(frozen=True)
class RecoveryStarts:
  states: Tensor
  labels: tuple[str, ...]
  class_ids: Tensor
  joint_targets: Tensor | None = None
  depth_bands_m: Tensor | None = None

  @classmethod
  def load(cls, path: Path, robot: Q1Robot, device: str) -> "RecoveryStarts":
    with np.load(path, allow_pickle=False) as archive:
      if str(archive["robot_name"].item()) != "q1_v3":
        raise ValueError(f"{path}: expected Q1 recovery states")
      if str(archive["asset_sha256"].item()) != robot.asset_sha256:
        raise RecoveryAssetMismatch(
          f"{path}: recovery state model assets do not match the XML"
        )
      if str(archive["root_quat_order"].item()) != "wxyz":
        raise ValueError(f"{path}: expected WXYZ root quaternions")
      if tuple(archive["robot_joint_names"].tolist()) != robot.joint_names:
        raise ValueError(f"{path}: recovery state joint order does not match the XML")
      qpos = np.asarray(archive["qpos"], dtype=np.float32)
      qvel = np.asarray(archive["qvel"], dtype=np.float32)
      label_array = archive["pose_class"]
      targets = (
        np.asarray(archive["joint_target_rad"], dtype=np.float32)
        if "joint_target_rad" in archive
        else None
      )
      bands = (
        np.asarray(archive["depth_band_m"], dtype=np.float32)
        if "depth_band_m" in archive
        else None
      )

    count = len(qpos)
    if not count or qpos.shape != (count, 29) or qvel.shape != (count, 28):
      raise ValueError(f"{path}: expected nonempty MuJoCo qpos [N,29] and qvel [N,28]")
    if label_array.shape != (count,) or label_array.dtype.kind != "U":
      raise ValueError(f"{path}: expected one text pose class per state")
    if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
      raise ValueError(f"{path}: nonfinite recovery state")
    if targets is not None and (
      targets.shape != (count, 22) or not np.isfinite(targets).all()
    ):
      raise ValueError(f"{path}: expected finite joint_target_rad with shape [N,22]")
    if bands is not None and (
      bands.shape != (count,) or not np.isfinite(bands).all() or np.any(bands <= 0)
    ):
      raise ValueError(f"{path}: expected positive finite depth_band_m labels [N]")
    if not np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0, atol=1e-4):
      raise ValueError(f"{path}: nonunit root quaternion")

    label_names, indices = np.unique(label_array, return_inverse=True)
    if "" in label_names:
      raise ValueError(f"{path}: empty pose class")
    states = torch.zeros(count, robot.state_dim)
    states[:, :29] = torch.from_numpy(qpos)
    velocity = torch.from_numpy(qvel)
    states[:, 29:32] = velocity[:, :3]
    # MuJoCo stores free-joint angular velocity in root-local axes.
    states[:, 32:35] = quat_apply(states[:, 3:7], velocity[:, 3:6])
    states[:, 35:57] = velocity[:, 6:]
    return cls(
      states.to(device),
      tuple(label_names.tolist()),
      torch.from_numpy(indices).to(device=device, dtype=torch.long),
      torch.from_numpy(targets).to(device) if targets is not None else None,
      torch.from_numpy(bands).to(device) if bands is not None else None,
    )

  def pool(self, labels: tuple[str, ...]) -> Tensor:
    missing = set(labels).difference(self.labels)
    if missing:
      raise ValueError(
        f"Start bank is missing pose classes: {', '.join(sorted(missing))}"
      )
    mask = torch.zeros_like(self.class_ids, dtype=torch.bool)
    for name in labels:
      mask |= self.class_ids == self.labels.index(name)
    return mask.nonzero(as_tuple=True)[0]
