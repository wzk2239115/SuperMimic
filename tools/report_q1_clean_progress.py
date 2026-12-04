"""Summarize existing paired clean PPO development reports without running simulations."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def training_counts(checkpoint, update, labels):
  metrics = Path(checkpoint).with_name("metrics.jsonl")
  if not metrics.is_file():
    return
  first = max(1, update - 99)
  sampled = wins = total = 0
  with metrics.open() as stream:
    for line in stream:
      # The live learner may be appending another row. All checkpoint rows
      # have already been flushed before the checkpoint becomes visible.
      if not line.endswith("\n"):
        break
      row = json.loads(line)
      if row["update"] > update:
        break
      if row["update"] >= first:
        sampled += 1
        for label in labels:
          counts = row["per_pose_class"][label]
          wins += counts["successful"]
          total += counts["episodes"]
  if sampled:
    print(
      f"  此训练日志截至该快照的最近 {sampled} 轮：从六类卧姿开始的训练回合，单条件干净站稳 {wins}/{total}"
    )


def report(work):
  checkpoints = sorted(
    work.glob("development-recovery_*.json"),
    key=lambda p: int(p.stem.rsplit("_", 1)[1]),
  )
  files = [
    work / "development-parent-policy.json",
    work / "development-previous-controller.json",
    *checkpoints,
  ]
  previous = None
  cohort = None
  for path in files:
    data = json.loads(path.read_text())
    episodes = data["episodes"]
    domains = [(d["timestep"], d["friction"]) for d in data["conditions"]]
    identity = (
      data["heldout_sha256"],
      data["required_stand_steps"],
      tuple(domains),
      tuple((e["start_index"], e["pose_class"]) for e in episodes),
    )
    if cohort is not None and cohort != identity:
      raise ValueError("Reports use different falls, conditions, or stand criteria")
    cohort = identity
    label = path.stem.removeprefix("development-")
    n = len(episodes)
    lengths = [e["longest_strict_stand_steps"] for e in episodes]
    wins = [len(domains) - len(e["failed_conditions"]) for e in episodes]
    milestones = [
      sum(e[k] is not None for e in episodes)
      for k in (
        "first_bilateral_support_step",
        "first_supported_lift_step",
        "first_strict_stand_step",
      )
    ]
    reasons = Counter(c["reason"] for e in episodes for c in e["failed_conditions"])
    print(f"\n{label}（{n} 个固定卧姿）")
    print(
      f"  标称条件下：建立双脚支撑 {milestones[0]}，抬身 {milestones[1]}，出现严格安静站姿 {milestones[2]}"
    )
    print(
      "  各条件干净站满 10 秒："
      + "，".join(
        f"{dt * 1000:g}ms/摩擦{mu:g} {d['passed']}/{n}"
        for (dt, mu), d in zip(domains, data["conditions"], strict=True)
      )
    )
    print(
      f"  至少通过一种条件 {sum(w > 0 for w in wins)}/{n}，六种全过 {data['stand_passed']}/{n}"
    )
    print(
      f"  每个卧姿取六种条件中最短的最长连续站稳时间：中位 {median(lengths) / 50:.2f}s，"
      f"最佳 {max(lengths) / 50:.2f}s，达到 2 秒 {sum(x >= 100 for x in lengths)}/{n}"
    )
    print(
      "  失败原因（按卧姿×条件计次）："
      + (", ".join(f"{k}={v}" for k, v in reasons.most_common()) or "无")
    )
    if previous is not None and path in checkpoints:
      training_counts(
        data["checkpoint"], int(label.rsplit("_", 1)[1]), data["per_pose_class"]
      )
      old_label, old = previous
      differences = [x - y for x, y in zip(lengths, old, strict=True)]
      print(
        f"  相对 {old_label}，同一卧姿的最差条件站稳时间："
        f"{sum(d > 0 for d in differences)} 个变长，{sum(d < 0 for d in differences)} 个变短"
      )
    if label != "previous-controller":
      previous = label, lengths


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("run_dir", type=Path)
  report(parser.parse_args().run_dir)
