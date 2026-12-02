"""Tune lift feedback on one reproduced failed handoff, then test its transfer in native MuJoCo."""

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from diagnose_q1_floor_handoff import ROOT

# A fixed starting proposal selected on a separate 26.4 cm simulated crouch.
# The server run re-evaluates it under exactly the same gates as every other proposal.
CROUCH_PROPOSAL = dict(
  phase_rate=0.46791601525966114,
  pitch_gain=1.1979334774145092,
  roll_gain=0.15333281301836954,
  load_gain=-0.0962405090000706,
  height_gain=3.70958589999735,
)


def propose(bounds, neutral, ranked, count, rng):
  """Stratified exploration followed by local perturbations of several leading trials."""
  low, high = np.asarray(list(bounds.values())).T
  unit = np.column_stack(
    [(rng.permutation(count) + rng.random(count)) / count for _ in bounds]
  )
  proposals = low + unit * (high - low)
  center = np.array([neutral[k] for k in bounds])
  if not ranked:
    # Include the previous slow controller and individual-axis probes as controls.
    proposals[0] = center
    if count > 1:
      proposals[1] = [CROUCH_PROPOSAL[k] for k in bounds]
    for row, axis in enumerate(range(len(bounds)), 2):
      if row >= count:
        break
      proposals[row] = center
      proposals[row, axis] = low[axis] + 0.7 * (high[axis] - low[axis])
  else:
    parents = np.array([[p["parameters"][k] for k in bounds] for p in ranked[:4]])
    local = count - max(1, count // 4)
    parents = parents[np.arange(local) % len(parents)]
    fraction = 0.19 if len(ranked) <= count else 0.09
    proposals[:local] = np.clip(
      parents + rng.normal(0, fraction, parents.shape) * (high - low), low, high
    )
  return [dict(zip(bounds, map(float, vector), strict=True)) for vector in proposals]


def evaluate(cfg, prior, prefix, name, params, detailed):
  from probe_q1_floor_teacher import verify_start

  from supermimic.recovery_lift_feedback import FeedbackParams

  if detailed:
    cfg.trace_dir.mkdir(parents=True, exist_ok=False)
  (row,) = verify_start(
    cfg,
    prior["start_index"],
    prior["start_kind"],
    [prefix],
    micro_variant=name,
    feedback_params=FeedbackParams(**params) if params is not None else None,
    lightweight=not detailed,
    score_lift=True,
    save_pose_trace=detailed,
  )
  return row


def rank_key(row):
  return (
    row["failure"] != "simulation_or_policy_error",
    row["stand_passed"],
    row["first_micro_lift_step"] is not None,
    row["longest_strict_stand_steps"],
    row["longest_micro_lift_steps"],
    row["best_lift_window_quality"],
  )


def metrics(row):
  return {
    key: row[key]
    for key in (
      "stand_passed",
      "failure",
      "first_support_handoff_step",
      "first_micro_lift_step",
      "longest_micro_lift_steps",
      "longest_strict_stand_steps",
      "lift_window_steps",
      "best_lift_window_quality",
      "first_micro_contact_loss_side",
    )
  }


def run(args):
  import torch
  from check_q1_lift_transfer import validate_transfer
  from q1_lift_case import exact_prefix, export_case, load_case
  from render_q1_lift_pair import render_lift_pair
  from run_q1_lift_followup import matched_handoff, reproduce

  from supermimic.recovery_lift_feedback import PARAMETER_BOUNDS, FeedbackParams

  started = time.monotonic()
  torch.set_num_threads(1)
  source = (args.replay_dir or args.case_dir).resolve()
  work = Path(
    tempfile.mkdtemp(
      prefix="lift-feedback-", dir=source if args.replay_dir else source.parent
    )
  )
  print(f"支撑后闭环搜索目录 {work}", flush=True)
  directory = source
  if args.replay_dir:
    directory = work / "case"
    export_case(args, directory)
    shutil.make_archive(
      str(work / "q1-lift-case"), "zip", root_dir=work, base_dir="case"
    )
    print(f"可下载的离线复验包 {work / 'q1-lift-case.zip'}", flush=True)
  cfg, data, prefix = load_case(directory, work)
  prior = data["frozen"]

  def detailed(name, params, subdir, previous=prior, sequence=prefix):
    return evaluate(
      replace(cfg, trace_dir=work / subdir), previous, sequence, name, params, True
    )

  original = detailed("original_micro", None, "original")
  reproduce(prior, original)
  neutral = asdict(FeedbackParams())
  control = detailed("lift_feedback", neutral, "zero-correction")
  reproduce(data["slow"], control)
  matched_handoff(original, control)
  source_prefix = exact_prefix(cfg, data)
  source_control = detailed(
    "original_micro", None, "reference-original", data["reference"], source_prefix
  )
  reproduce(data["reference"], source_control)
  rng = np.random.default_rng(args.seed)
  trials = []
  preserved = None
  with ProcessPoolExecutor(
    args.workers, mp_context=multiprocessing.get_context("spawn")
  ) as pool:
    for generation in range(args.rounds):
      ranked = sorted(trials, key=lambda t: rank_key(t["result"]), reverse=True)
      batch = propose(PARAMETER_BOUNDS, neutral, ranked, args.population, rng)
      jobs = [
        pool.submit(evaluate, cfg, prior, prefix, "lift_feedback", p, False)
        for p in batch
      ]
      standers = []
      for p, job in zip(batch, jobs, strict=True):
        row = job.result()
        matched_handoff(original, row)
        trials.append(
          {"generation": generation + 1, "parameters": p, "result": metrics(row)}
        )
        if row["stand_passed"]:
          standers.append(trials[-1])
      # All standers have passed the full dwell. Preserve the known source skill
      # before using any new poses, then lock the first passing set in proposal order.
      for offset in range(0, len(standers), args.workers):
        group = standers[offset : offset + args.workers]
        checks = [
          pool.submit(
            evaluate,
            cfg,
            data["reference"],
            source_prefix,
            "lift_feedback",
            t["parameters"],
            False,
          )
          for t in group
        ]
        for t, check in zip(group, checks, strict=True):
          r = check.result()
          matched_handoff(source_control, r)
          t["reference_stood"] = r["stand_passed"]
          if preserved is None and r["stand_passed"]:
            preserved = t
        if preserved is not None:
          break
      best = max(trials, key=lambda t: rank_key(t["result"]))
      print(
        json.dumps(
          {
            "round": generation + 1,
            "evaluated": len(trials),
            "best": best["result"],
            "stood_on_both": preserved is not None,
          }
        ),
        flush=True,
      )
      if preserved is not None:
        best = preserved
        break

  (work / "trials.json").write_text(
    json.dumps(trials, indent=2, allow_nan=False) + "\n"
  )
  champion = detailed("lift_feedback", best["parameters"], "selected")
  matched_handoff(original, champion)
  if metrics(champion) != best["result"]:
    raise ValueError("Selected feedback did not reproduce its original search rollout")
  source_result = detailed(
    "lift_feedback",
    best["parameters"],
    "reference-feedback",
    data["reference"],
    source_prefix,
  )
  matched_handoff(source_control, source_result)
  if (
    "reference_stood" in best
    and best["reference_stood"] != source_result["stand_passed"]
  ):
    raise ValueError("The source stand result changed on detailed replay")
  gif = work / "comparison.gif"
  render_lift_pair(cfg.robot_xml, original, champion, gif)
  result = {
    "work_dir": str(work),
    "tuning_start_index": prior["start_index"],
    "tuning_starts": 1,
    "trials": len(trials),
    "original": metrics(original),
    "zero_correction": metrics(control),
    "selected": metrics(champion),
    "selected_parameters": best["parameters"],
    "reference_stood_with_feedback": source_result["stand_passed"],
    "stood_on_both": champion["stand_passed"] and source_result["stand_passed"],
    "comparison_gif": str(gif),
    "demonstration": champion.get("trace"),
  }
  if args.replay_dir:
    result["portable_case_zip"] = str(work / "q1-lift-case.zip")
  (work / "replay-details.json").write_text(
    json.dumps(
      {
        "original": original,
        "zero_correction": control,
        "selected": champion,
        "reference_original": source_control,
        "reference_feedback": source_result,
      },
      indent=2,
      allow_nan=False,
    )
    + "\n"
  )
  result["fresh_nearby"] = None
  if result["stood_on_both"]:
    (work / "selected.json").write_text(
      json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    transfer = validate_transfer(
      cfg,
      FeedbackParams(**best["parameters"]),
      work / "transfer",
      previous_banks=(cfg.starts, directory / "excluded.npz"),
      workers=min(4, args.workers),
    )
    result["fresh_nearby"] = {
      k: transfer[k] for k in ("starts", "original_micro", "feedback")
    }
  result["elapsed_seconds"] = round(time.monotonic() - started, 1)
  (work / "summary.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
  )
  print(json.dumps(result, allow_nan=False), flush=True)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument("--replay-dir", type=Path, help="Finished lift-replay directory")
  source.add_argument(
    "--case-dir", type=Path, help="Case directory from a downloaded q1-lift-case.zip"
  )
  parser.add_argument("--start-index", type=int, default=1)
  parser.add_argument("--workers", type=int, default=12)
  parser.add_argument("--population", type=int, default=24)
  parser.add_argument("--rounds", type=int, default=3)
  parser.add_argument("--seed", type=int, default=51991)
  parser.add_argument("--micro-checkpoint", type=Path)
  parser.add_argument("--deep-checkpoint", type=Path)
  parser.add_argument("--deep-starts", type=Path)
  args = parser.parse_args()
  if (
    min(args.population, args.rounds, args.workers) < 1
    or args.seed < 0
    or args.start_index < 1
  ):
    parser.error("Positive budgets and a non-source start are required")
  sys.path.insert(0, str(ROOT / "src"))
  os.environ.update(
    {"CUDA_VISIBLE_DEVICES": "", "MUJOCO_GL": "disable", "OMP_NUM_THREADS": "1"}
  )
  os.environ.pop("PYOPENGL_PLATFORM", None)
  run(args)


if __name__ == "__main__":
  main()
