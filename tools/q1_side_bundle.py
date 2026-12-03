"""Move a tested Q1 floor policy and its exact evaluation inputs between machines."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile


def read(path):
  return json.loads(path.read_text())


def versions():
  result = {"python": sys.version.split()[0]}
  for name in ("torch", "mujoco", "numpy"):
    try:
      result[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
      pass
  return result


def sha(path):
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(run, output):
  result = read(run / "test.json")
  chosen = read(run / "selected-controller.json")
  if (
    result["settings"] != chosen["settings"]
    or result["controller"] != chosen["controller"]
  ):
    raise ValueError("Selected controller and test controller differ")
  files = {
    "policy.pt": (Path(chosen["checkpoint"]), "checkpoint_sha256"),
    "test.npz": (run / "test.npz", "heldout_sha256"),
    "train.npz": (Path(chosen["train_bank"]), "training_sha256"),
  }
  if not result["checked_pose_overlap"] or not all(
    sha(p) == result[k] for p, k in files.values()
  ):
    raise ValueError(
      "Checkpoint or pose banks do not match the original independent test"
    )
  paired = read(run / "paired-test.json")
  if (
    paired["overall"][1] != result["stand_passed"]
    or paired["total"] != result["evaluated_starts"]
  ):
    raise ValueError("Paired report and final test disagree")
  output = output.resolve()
  with TemporaryDirectory(dir=output.parent) as tmp:
    staging = Path(tmp) / "bundle.zip"
    with ZipFile(staging, "w", ZIP_DEFLATED, compresslevel=2) as bundle:
      for name, (source, _) in files.items():
        bundle.write(source, name)
      for name in ("selected-controller.json", "test.json", "paired-test.json"):
        bundle.write(run / name, name)
      bundle.writestr("versions.json", json.dumps(versions()))
      gifs = sorted(run.glob("stand-inspection-*/six-poses.gif"))
      if gifs:
        bundle.write(gifs[-1], "server-six-poses.gif")
    if output.exists():
      with ZipFile(output) as old, ZipFile(staging) as new:
        if [(i.filename, i.CRC, i.file_size) for i in old.infolist()] != [
          (i.filename, i.CRC, i.file_size) for i in new.infolist()
        ]:
          raise FileExistsError(f"Different bundle already exists at {output}")
    else:
      os.link(staging, output)
  print(f"可下载 {output}  ({output.stat().st_size / 1024**2:.1f} MiB)")


def replay_rows(cfg, indices, examples):
  from search_q1_side_8gpu import Settings, adaptive_rows, incumbent_rows

  evaluator = (
    incumbent_rows if Settings(**cfg.settings) == Settings() else adaptive_rows
  )
  # Capture failures as well as successes in this replay, without rerunning their physics.
  return evaluator(cfg, indices, set(indices))


def verify(package, parent, workers):
  sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
  os.environ.setdefault("MUJOCO_GL", "disable")
  from inspect_q1_stand import inspect_trace, render
  from search_q1_side_8gpu import XML, CandidateConfig, Settings, native_eval, paired

  from supermimic.robot import Q1Robot

  parent.mkdir(parents=True, exist_ok=True)
  out = Path(mkdtemp(prefix="q1-mac-replay-", dir=parent)).resolve()
  print("复验目录", out, flush=True)
  with ZipFile(package) as bundle:
    names = [
      "policy.pt",
      "test.npz",
      "train.npz",
      "selected-controller.json",
      "test.json",
      "paired-test.json",
      "versions.json",
    ]
    if "server-six-poses.gif" in bundle.namelist():
      names.append("server-six-poses.gif")
    for name in names:
      with bundle.open(name) as src, (out / name).open("xb") as dest:
        shutil.copyfileobj(src, dest)
  original = read(out / "test.json")
  controller = read(out / "selected-controller.json")
  config = Settings(**controller["settings"])
  expected_controller = (
    "policy_then_settle" if config == Settings() else "adaptive_settle"
  )
  if (
    controller["settings"] != original["settings"]
    or controller["controller"] != expected_controller
    or original["controller"] != expected_controller
    or not original["checked_pose_overlap"]
  ):
    raise ValueError("Mismatched controller and reference report")
  for name, key in (
    ("policy.pt", "checkpoint_sha256"),
    ("test.npz", "heldout_sha256"),
    ("train.npz", "training_sha256"),
  ):
    if sha(out / name) != original[key]:
      raise ValueError(f"Hash mismatch: {name}")
  robot = Q1Robot(XML)
  if robot.asset_sha256 != original["robot_asset_sha256"]:
    raise ValueError("Q1 model assets differ")
  cfg = CandidateConfig(
    XML,
    out / "test.npz",
    out / "policy.pt",
    out / "local-test.json",
    train_starts=out / "train.npz",
    episode_steps=original["episode_steps"],
    trace_dir=out / "traces",
    workers=workers,
    settings=controller["settings"],
  )
  local = native_eval(
    cfg,
    replay_rows,
    experiment={"controller": expected_controller, "settings": controller["settings"]},
  )
  counts = paired(original, local)
  episodes = sorted(local["episodes"], key=lambda r: r["start_index"])
  left_out = {r["start_index"] for r in original["episodes"] if not r["stand_passed"]}
  local_out = {r["start_index"] for r in episodes if not r["stand_passed"]}
  summary = dict(
    server_vs_local=counts,
    server_failed=sorted(left_out),
    local_failed=sorted(local_out),
    changed_outcomes=sorted(left_out ^ local_out),
    server_versions=read(out / "versions.json"),
    local_versions=versions(),
  )
  (out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
  failed = [r for r in episodes if r["start_index"] in left_out | local_out]
  for offset in range(0, len(failed), 6):
    clips = {
      f"{r['pose_class']} #{r['start_index']}": inspect_trace(robot, r)[0]
      for r in failed[offset : offset + 6]
    }
    render(robot, clips, out / f"failures-{offset // 6 + 1}.gif")
  print("复验结果", json.dumps(summary, ensure_ascii=False), flush=True)


def main():
  p = argparse.ArgumentParser(description=__doc__)
  sub = p.add_subparsers(dest="command", required=True)
  export = sub.add_parser("pack")
  export.add_argument("run", type=Path)
  export.add_argument("output", type=Path)
  check = sub.add_parser("verify")
  check.add_argument("bundle", type=Path)
  check.add_argument("--output-dir", type=Path, required=True)
  check.add_argument("--workers", type=int, default=6)
  a = p.parse_args()
  if a.command == "pack":
    pack(a.run, a.output)
  else:
    if a.workers < 1:
      p.error("workers must be positive")
    verify(a.bundle, a.output_dir, a.workers)


if __name__ == "__main__":
  main()
