#!/usr/bin/env bash
# Generate scored rollouts and independently replay the survivors on CPU.
set -euo pipefail

PY="${1:?Pass the existing A6000 training Python.}"
DEEP="${2:?Pass the previous deep-support run directory containing train.npz and heldout.npz.}"
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
DEEP="$(realpath "$DEEP")"
test -s "$DEEP/train.npz"
test -s "$DEEP/heldout.npz"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
mkdir -p "$PWD/logs"
RUN="$(mktemp -d "$PWD/logs/q1-roll-search.XXXXXX")"
XML=assets/q1_v3/xml/q1_v3_mc.xml
echo "Q1 roll search: $RUN"

"$PY" -u tools/generate_q1_random_falls.py --seed 0 --per-mode 8 \
  --output "$RUN/falls-train.npz" >"$RUN/falls-train.json" &
train_pid=$!
"$PY" -u tools/generate_q1_random_falls.py --seed 7 --per-mode 8 \
  --output "$RUN/falls-heldout.npz" >"$RUN/falls-heldout.json" &
heldout_pid=$!
"$PY" -u -m supermimic recovery-deep-distill --robot-xml "$XML" \
  --starts "$DEEP/train.npz" --heldout "$DEEP/heldout.npz" \
  --output-dir "$RUN/deep" >"$RUN/deep.log" &
deep_pid=$!
status=0
for pid in "$train_pid" "$heldout_pid" "$deep_pid"; do
  wait "$pid" || status=$?
done
if ((status != 0)); then
  echo "CPU preparation failed. Check $RUN" >&2
  exit "$status"
fi
cat "$RUN/falls-train.json" "$RUN/falls-heldout.json"
"$PY" -u tools/prepare_q1_bridge_starts.py --robot-xml "$XML" \
  --random-falls "$RUN/falls-train.npz" --output "$RUN/search-starts.npz"

status=0
timeout -s INT -k 15s 280s "$PY" -u -m torch.distributed.run \
  --standalone --nproc-per-node 8 --module supermimic.recovery_bridge_search \
  --robot-xml "$XML" --starts "$RUN/search-starts.npz" --deep-starts "$DEEP/train.npz" \
  --output-dir "$RUN/candidates" --device cuda --population 128 \
  --generations 8 --steps 150 --candidate-count 2 --max-seconds 235 \
  || status=$?
if ((status != 0 && status != 124)); then
  exit "$status"
fi

shopt -s nullglob
candidates=("$RUN"/candidates/*.npz)
if ((${#candidates[@]} == 0)); then
  echo "No candidate rollouts were saved in $RUN" >&2
  exit 1
fi
"$PY" -u -m supermimic.recovery_bridge_eval \
  --robot-xml "$XML" --starts "$RUN/search-starts.npz" --candidates "${candidates[@]}" \
  --deep-starts "$DEEP/train.npz" --deep-checkpoint "$RUN/deep/deep_support_policy.pt" \
  --try-early-handoff --max-candidates 48 --output "$RUN/eval.json" --trace-dir "$RUN/traces"
