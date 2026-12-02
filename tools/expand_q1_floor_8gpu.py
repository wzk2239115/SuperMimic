"""Expand a verified Q1 recovery library across floor poses and test transfer in native MuJoCo."""

import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from diagnose_q1_floor_handoff import ROOT
from q1_floor_references import nearest_floor_demo
from search_q1_floor_tracking import counts, load_experiment, read, save


def library_from_run(run, work):
  from q1_floor_references import floor_pose

  from supermimic.recovery_deep_distill import digest
  from supermimic.recovery_floor_tracking import FloorTrackingParams
  from supermimic.recovery_token_actor import load_demonstration
  from supermimic.robot import Q1Robot

  cfg, lift, alt, anchors, dev = load_experiment(run.parent, work)
  prior = read(run / "summary.json")
  spec = prior["selected_controller"]
  if not prior["promoted"]:
    raise ValueError(
      "Expected a floor controller that passed development and both anchor checks"
    )
  trials = {s.label: s for s in anchors + dev}
  manifest = read(run / "development-demonstrations.json")
  if (
    len(manifest) != prior["development_demonstration_count"]
    or not {"source", "previous-lift"} <= manifest.keys()
  ):
    raise ValueError("Missing development demonstrations")
  paths = [cfg.demo, alt]
  robot = Q1Robot(cfg.robot_xml)
  for name, record in manifest.items():
    s = trials[name]
    path = Path(record["path"])
    demo = load_demonstration(path, robot, "cpu")
    with (
      np.load(path, allow_pickle=False) as data,
      np.load(s.bank, allow_pickle=False) as bank,
    ):
      index = s.previous["start_index"]
      if (
        demo.sha256 != record["sha256"]
        or data["source_starts_sha256"].item() != digest(s.bank)
        or int(data["source_start_index"]) != index
        or not np.allclose(
          floor_pose(data["qpos"][0]),
          floor_pose(bank["qpos"][index]),
          atol=1e-4,
          rtol=0,
        )
      ):
        raise ValueError(f"{name}: mismatched verified physical start or demonstration")
    if name not in ("source", "previous-lift"):
      paths.append(path)
  return (
    cfg,
    lift,
    FloorTrackingParams(**spec["parameters"]),
    spec["reference_mode"],
    paths,
  )


def prepare_bank(cfg, work, split, near_count, per_class, seed, excluded):
  from check_q1_lift_transfer import disjoint_neighbors
  from generate_q1_random_falls import MODES, generate
  from probe_q1_floor_teacher import prepare_neighborhood

  near, varied = work / f"{split}-near.npz", work / f"{split}-varied.npz"
  prepare_neighborhood(cfg.robot_xml, cfg.demo, near, neighbors=near_count, seed=seed)
  generate(cfg.robot_xml, varied, per_class, seed + 1, 3000)
  out = work / f"{split}.npz"
  with np.load(near, allow_pickle=False) as a, np.load(varied, allow_pickle=False) as b:
    metadata = {
      k: a[k]
      for k in ("robot_name", "root_quat_order", "robot_joint_names", "asset_sha256")
    }
    if any(not np.array_equal(v, b[k]) for k, v in metadata.items()):
      raise ValueError("Mixed Q1 assets in fall bank")
    if list(b["pose_class"]) != list(np.repeat(MODES, per_class)):
      raise ValueError("Missing a registered class in fall bank")
    fields = {k: np.concatenate([a[k], b[k]]) for k in ("qpos", "qvel", "pose_class")}
    fields["joint_target_rad"] = np.concatenate(
      [a["joint_target_rad"], b["qpos"][:, 7:]]
    )
    kinds = (
      ["exact_reference"] + ["nearby"] * near_count + ["independent"] * len(b["qpos"])
    )
    with out.open("xb") as stream:
      np.savez_compressed(stream, **metadata, **fields, start_kind=kinds, seed=seed)
  disjoint_neighbors(out, excluded, expected=len(kinds) - 1)
  return out


def live(
  cfg, index, lift, floor, reference, budget, directory, *, seed=None, detailed=False
):
  from probe_q1_floor_teacher import Prefix, verify_start

  from supermimic.recovery_lift_feedback import FEEDBACK_VARIANT

  with np.load(cfg.starts, allow_pickle=False) as bank:
    kind = str(bank["start_kind"][index])
  # The online tracker supplies the commands. The empty command template only specifies its horizon.
  prefix = Prefix(reference, 0, "floor_tracking", np.zeros((budget, 22), np.float32))
  (row,) = verify_start(
    replace(cfg, trace_dir=directory),
    index,
    kind,
    [prefix],
    micro_variant=FEEDBACK_VARIANT,
    feedback_params=lift,
    floor_params=floor,
    floor_demo=reference,
    floor_seed_path=seed,
    lightweight=not detailed,
    save_pose_trace=detailed,
    score_floor=True,
  )
  return row


def shortlist(cfg, index, path, seed_file, lift):
  from probe_q1_floor_teacher import read_prefixes, verify_start

  from supermimic.recovery_deep_distill import digest
  from supermimic.recovery_lift_feedback import FEEDBACK_VARIANT
  from supermimic.robot import Q1Robot

  with (
    np.load(path, allow_pickle=False) as file,
    np.load(seed_file, allow_pickle=False) as seed,
  ):
    if (
      file["native_seed_sha256"].item() != digest(seed_file)
      or file["floor_reference_sha256"].item() != seed["floor_reference_sha256"].item()
    ):
      raise ValueError("The GPU search did not use the registered native seed")
  with np.load(cfg.starts, allow_pickle=False) as bank:
    count = len(bank["qpos"])
    kind = str(bank["start_kind"][index])
  entries = read_prefixes(
    path,
    digest(cfg.starts),
    Q1Robot(cfg.robot_xml).asset_sha256,
    digest(cfg.demo),
    count,
  )
  if (
    not entries
    or any(i != index for i, _ in entries)
    or sum(p.arm == "target_tracking" for _, p in entries) != 1
  ):
    raise ValueError("Invalid GPU shortlist")
  return verify_start(
    cfg,
    index,
    kind,
    [p for _, p in entries],
    micro_variant=FEEDBACK_VARIANT,
    feedback_params=lift,
    score_floor=True,
    save_pose_trace=True,
  )


def paired(cfg, index, lift, floor, mode, refs, expanded, budget, out, details=False):
  incumbent = (
    nearest_floor_demo(cfg.starts, index, refs[:2]) if mode == "nearest" else refs[0]
  )
  selections = {
    "nominal": incumbent,
    "demonstrations": nearest_floor_demo(cfg.starts, index, refs),
    "selected": nearest_floor_demo(cfg.starts, index, expanded),
  }
  # When two libraries select the same reference their deterministic rollout is identical.
  evaluated = {}
  row = {
    "start_index": index,
    "incumbent_ref": str(incumbent),
    "expanded_ref": str(selections["selected"]),
  }
  for arm, path in selections.items():
    if path not in evaluated:
      evaluated[path] = live(
        cfg, index, lift, floor, path, budget, out / arm, detailed=details
      )
    row[arm] = evaluated[path]
  row["demonstrations_ref"] = str(selections["demonstrations"])
  return row


def pool_map(func, jobs, workers):
  if workers == 1:
    return [func(*job) for job in jobs]
  with ProcessPoolExecutor(
    min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")
  ) as pool:
    futures = [pool.submit(func, *job) for job in jobs]
    return [f.result() for f in futures]


def initial(cfg, index, lift, floor, refs, budget, work):
  return live(
    cfg,
    index,
    lift,
    floor,
    nearest_floor_demo(cfg.starts, index, refs),
    budget,
    work / f"teacher-{index}",
    seed=work / "seeds" / f"start-{index}.npz",
    detailed=True,
  )


def admit(cfg, index, lift, floor, budget, work, before, candidates):
  """A saved command replay may stand but its re-tracked trajectory can diverge."""
  from supermimic.recovery_token_actor import load_demonstration
  from supermimic.robot import Q1Robot

  robot = Q1Robot(cfg.robot_xml)
  checks = []
  for row in [before, *candidates]:
    if row["stand_passed"]:
      path = Path(row["trace"])
      load_demonstration(path, robot, "cpu")
      test = live(
        cfg,
        index,
        lift,
        floor,
        path,
        budget,
        work / f"admission-{index}",
        detailed=False,
      )
      checks.append(
        {
          "demonstration": str(path),
          "stood": test["stand_passed"],
          "failure": test["failure"],
        }
      )
      if test["stand_passed"]:
        return str(path), checks
  return None, checks


def cpu_search(cfg):
  # The CPU smoke run uses an independent one-rank worker per start.
  from supermimic.recovery_prefix_search import search

  search(cfg)


def grouped_results(bank, pairs):
  from check_q1_floor_transfer import paired_counts

  with np.load(bank, allow_pickle=False) as data:
    labels = data["pose_class"].tolist()
    kinds = data["start_kind"].tolist()
  report = {}
  for group in ("nearby", "independent"):
    subset = [p for p in pairs if kinds[p["start_index"]] == group]
    # paired_counts reports the one-based indices inside its group. Preserve the bank map.
    summary = paired_counts(
      [dict(p, start_index=i) for i, p in enumerate(subset, 1)], len(subset)
    )
    marginal = paired_counts(
      [
        dict(p, start_index=i, nominal=p["demonstrations"])
        for i, p in enumerate(subset, 1)
      ],
      len(subset),
    )
    report[group] = dict(
      starts=len(subset),
      bank_indices=[p["start_index"] for p in subset],
      incumbent=summary["nominal"],
      prior_development_library=marginal["nominal"],
      expanded=summary["selected"],
      paired_stands_vs_development_library=marginal["paired"]["stood"],
      paired_stands=summary["paired"]["stood"],
    )
    if group == "independent":
      report[group]["per_pose_class"] = {
        label: {
          arm: counts([p[key] for p in subset if labels[p["start_index"]] == label])
          for arm, key in (
            ("incumbent", "nominal"),
            ("prior_development_library", "demonstrations"),
            ("expanded", "selected"),
          )
        }
        for label in sorted({labels[p["start_index"]] for p in subset})
      }
  return report


def run(args):
  import torch
  from render_q1_lift_pair import render_lift_pair

  from supermimic.recovery_deep_distill import digest
  from supermimic.recovery_prefix_search import Config
  from supermimic.recovery_token_actor import load_demonstration
  from supermimic.robot import Q1Robot

  if args.device == "cuda" and torch.cuda.device_count() < 8:
    raise ValueError("This run requires eight visible CUDA devices")
  torch.set_num_threads(1)
  started = time.monotonic()
  run_dir = args.floor_run.resolve()
  work = Path(tempfile.mkdtemp(prefix="floor-library-", dir=run_dir))
  print(f"多卧姿起身搜索目录 {work}", flush=True)
  cfg, lift, floor, mode, refs = library_from_run(run_dir, work)
  robot = Q1Robot(cfg.robot_xml)
  budget = len(load_demonstration(cfg.demo, robot, "cpu").phase_rows[0]) + 50
  excluded = [
    cfg.starts,
    run_dir.parent / "case/excluded.npz",
    run_dir.parent / "transfer/starts.npz",
    run_dir / "transfer/starts.npz",
  ]
  bank = prepare_bank(cfg, work, "development", 2, 1, 403207, excluded)
  dev = replace(cfg, starts=bank)
  with np.load(bank, allow_pickle=False) as a:
    classes = a["pose_class"].tolist()
    kinds = a["start_kind"].tolist()
  indices = list(range(1, 9))
  (work / "seeds").mkdir()
  before = pool_map(
    initial, [(dev, i, lift, floor, refs, budget, work) for i in indices], args.workers
  )
  save(work / "closed-loop-seeds.json", before)
  print(
    json.dumps(
      dict(
        development_starts=8,
        initial_closed_loop=counts(before),
        population_per_gpu=args.population,
        generations=args.generations,
      )
    ),
    flush=True,
  )
  options = Config(
    cfg.robot_xml,
    bank,
    cfg.demo,
    work / "candidates",
    population=args.population,
    generations=args.generations,
    candidate_count=3,
    knots=6,
    native_seed_dir=work / "seeds",
    settle_steps=0,
    start_indices=tuple(indices),
    seed=60181,
  )
  if args.device == "cuda":
    subprocess.run(
      [
        sys.executable,
        "-u",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        "8",
        "--module",
        "supermimic.recovery_prefix_search",
        "--robot-xml",
        str(cfg.robot_xml),
        "--starts",
        str(bank),
        "--demo",
        str(cfg.demo),
        "--output-dir",
        str(options.output_dir),
        "--native-seed-dir",
        str(options.native_seed_dir),
        "--population",
        str(options.population),
        "--generations",
        str(options.generations),
        "--candidate-count",
        "3",
        "--knots",
        "6",
        "--settle-steps",
        "0",
        "--seed",
        str(options.seed),
        "--start-indices",
        *map(str, indices),
      ],
      check=True,
    )
  else:
    pool_map(
      cpu_search,
      [(replace(options, device="cpu", start_indices=(i,)),) for i in indices],
      args.workers,
    )
  jobs = [
    (
      replace(dev, trace_dir=work / f"verified-{i}"),
      i,
      options.output_dir / f"rank{rank if args.device == 'cuda' else 0}_start{i}.npz",
      work / "seeds" / f"start-{i}.npz",
      lift,
    )
    for rank, i in enumerate(indices)
  ]
  measured = pool_map(shortlist, jobs, args.workers)
  save(work / "candidate-replays.json", measured)
  admitted = pool_map(
    admit,
    [
      (dev, i, lift, floor, budget, work, old, candidates)
      for i, old, candidates in zip(indices, before, measured, strict=True)
    ],
    args.workers,
  )
  expanded = list(refs)
  by_start = []
  for i, old, rows, (admitted_path, checks) in zip(
    indices, before, measured, admitted, strict=True
  ):
    passes = [r for r in rows if r["stand_passed"]]
    success = old if old["stand_passed"] else next(iter(passes), None)
    if admitted_path is not None:
      expanded.append(Path(admitted_path))
    by_start.append(
      dict(
        index=i,
        pose_class=classes[i],
        kind=kinds[i],
        initial_stood=old["stand_passed"],
        zero_residual_stood=next(
          r["stand_passed"] for r in rows if r["arm"] == "target_tracking"
        ),
        searched_stood=any(r["stand_passed"] for r in rows if r["arm"] == "search"),
        verified=success is not None,
        admitted_reference=admitted_path,
        retracking_checks=checks,
        demonstration=success["trace"] if success else None,
      )
    )
  # Freeze the library before generating the evaluation poses. Never append a test trajectory.
  library = {
    "references": [{"path": str(p), "sha256": digest(p)} for p in expanded],
    "selection": "nearest",
    "initial_references": len(refs),
    "development": by_start,
    "floor_parameters": vars(floor),
    "lift_parameters": vars(lift),
    "budget": budget,
    "micro_reference": str(cfg.demo),
    "micro_reference_sha256": digest(cfg.demo),
    "source_floor_run": str(run_dir),
    "development_bank_sha256": digest(bank),
  }
  save(work / "frozen-library.json", library)
  print(
    json.dumps(
      dict(
        verified_development_starts=sum(r["verified"] for r in by_start),
        library_size=len(expanded),
      )
    ),
    flush=True,
  )
  test = prepare_bank(cfg, work, "test", 8, 2, 813719, [*excluded, bank])
  test_cfg = replace(cfg, starts=test)
  pairs = pool_map(
    paired,
    [
      (test_cfg, i, lift, floor, mode, refs, expanded, budget, work / f"test-{i}")
      for i in range(1, 21)
    ],
    args.workers,
  )
  save(work / "test-replays.json", pairs)
  # Show a gained stand if one exists, else the first observed behavioral difference.
  inspect = max(
    pairs,
    key=lambda p: (
      int(p["selected"]["stand_passed"]) - int(p["nominal"]["stand_passed"]),
      p["expanded_ref"] != p["incumbent_ref"],
    ),
  )
  i = inspect["start_index"]
  detail = paired(
    test_cfg,
    i,
    lift,
    floor,
    mode,
    refs,
    expanded,
    budget,
    work / "comparison",
    True,
  )
  for arm in ("nominal", "selected"):
    for k in (
      "stand_passed",
      "first_support_handoff_step",
      "first_micro_lift_step",
      "evaluated_steps",
      "failure",
    ):
      if detail[arm][k] != inspect[arm][k]:
        raise ValueError("The paired GIF replay did not reproduce the test")
  gif = work / "comparison.gif"
  render_lift_pair(
    cfg.robot_xml,
    detail["nominal"],
    detail["selected"],
    gif,
    labels=("Previous library", "Expanded library"),
  )
  result = dict(
    work_dir=str(work),
    device=args.device,
    search_starts=8,
    development=by_start,
    initial_references=len(refs),
    frozen_references=len(expanded),
    independent_test=grouped_results(test, pairs),
    comparison_gif=str(gif),
    comparison_start=i,
    frozen_library=str(work / "frozen-library.json"),
    elapsed_seconds=round(time.monotonic() - started, 1),
  )
  save(work / "summary.json", result)
  print(json.dumps(result, allow_nan=False), flush=True)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--floor-run", required=True, type=Path)
  parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
  parser.add_argument("--population", type=int, default=64)
  parser.add_argument("--generations", type=int, default=3)
  parser.add_argument("--workers", type=int, default=12)
  args = parser.parse_args()
  if args.population < 4 or min(args.generations, args.workers) < 1:
    parser.error("Require population >=4 and positive generations and workers")
  sys.path.insert(0, str(ROOT / "src"))
  os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, [str(ROOT / "src"), os.getenv("PYTHONPATH")])
  )
  os.environ.update(
    MUJOCO_GL="disable", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"
  )
  os.environ.pop("PYOPENGL_PLATFORM", None)
  run(args)


if __name__ == "__main__":
  main()
