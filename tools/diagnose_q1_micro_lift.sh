#!/usr/bin/env bash
# Compare saved Q1 micro-lift checkpoints and execution modes on CPU.
set -euo pipefail

PY="${1:?Pass the existing training Python.}"
MICRO="${2:?Pass the saved micro-lift run directory.}"
ROLL="${3:?Pass the saved roll-search run directory.}"
DEEP="${4:?Pass the saved deep-support run directory.}"
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
MICRO="$(realpath "$MICRO")"
ROLL="$(realpath "$ROLL")"
DEEP="$(realpath "$DEEP")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
XML=assets/q1_v3/xml/q1_v3_mc.xml
STARTS="$ROLL/search-starts.npz"
CANDIDATE="$ROLL/candidates/rank2_start1.npz"
TRAIN="$MICRO/window/train.npz"
HELDOUT="$MICRO/window/heldout.npz"
for input in "$STARTS" "$CANDIDATE" "$TRAIN" "$HELDOUT" "$DEEP/train.npz" "$ROLL/deep/deep_support_policy.pt"; do
  if [[ ! -s "$input" ]]; then
    printf 'Missing input %s\n' "$input" >&2
    exit 1
  fi
done

shopt -s nullglob
checkpoints=("$MICRO"/train/recovery_*.pt)
if ((${#checkpoints[@]} == 0)); then
  printf 'No saved micro-lift checkpoints in %s\n' "$MICRO/train" >&2
  exit 1
fi
LATEST="$(printf '%s\n' "${checkpoints[@]}" | sort -V | tail -n 1)"
OUT="$(mktemp -d "$MICRO/diagnostics.XXXXXX")"
printf 'CPU diagnostics %s\n' "$OUT"

jobs=()
launch() {
  local name="$1" weights="$2" bank="$3"
  shift 3
  "$PY" -u -m supermimic.recovery_micro_eval \
    --robot-xml "$XML" --starts "$STARTS" --candidate "$CANDIDATE" --candidate-row 0 \
    --heldout "$bank" --checkpoint "$weights" --max-starts 6 --cpu-threads 1 \
    --output "$OUT/$name.json" "$@" >"$OUT/$name.log" 2>&1 &
  jobs+=("$!")
}
for checkpoint in "${checkpoints[@]}"; do
  name="$(basename "$checkpoint" .pt)"
  launch "heldout_replay_$name" "$checkpoint" "$HELDOUT" \
    --deep-starts "$DEEP/train.npz" --deep-checkpoint "$ROLL/deep/deep_support_policy.pt" \
    --trace-dir "$OUT/traces_$name"
done
launch heldout_reset_latest "$LATEST" "$HELDOUT" --start-mode reset
launch heldout_replay_sampled_latest "$LATEST" "$HELDOUT" --sample-seed 29
launch heldout_reset_sampled_latest "$LATEST" "$HELDOUT" --start-mode reset --sample-seed 29
launch train_reset_latest "$LATEST" "$TRAIN" --allow-training-bank --start-mode reset
launch train_replay_latest "$LATEST" "$TRAIN" --allow-training-bank
launch train_reset_sampled_latest "$LATEST" "$TRAIN" --allow-training-bank --start-mode reset --sample-seed 29

status=0
for pid in "${jobs[@]}"; do
  wait "$pid" || status=$?
done
if ((status != 0)); then
  printf 'At least one evaluation failed. See %s/*.log\n' "$OUT" >&2
  exit "$status"
fi

"$PY" - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

folder = Path(sys.argv[1])
fields = (
  "evaluated_starts", "micro_lift_passed", "stand_passed",
  "best_supported_peak_pelvis_height_m", "longest_supported_in_band_steps",
  "longest_training_goal_steps", "longest_micro_lift_steps",
  "contact_loss_by_side", "failed_in_band_subgates",
)
summary = {}
for file in sorted(folder.glob("*.json")):
  result = json.loads(file.read_text())
  summary[file.stem] = {k: result[k] for k in fields}
  summary[file.stem]["checkpoint"] = Path(result["checkpoint"]).name
report = {"diagnostics_dir": str(folder), "cases": summary}
(folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
for case, metrics in summary.items():
  print(json.dumps({"case": case, **metrics}))
print(json.dumps({"diagnosis_summary": str(folder / "summary.json")}))
PY
