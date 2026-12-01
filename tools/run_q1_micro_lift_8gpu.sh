#!/usr/bin/env bash
# Train an intermediate lift from a physically captured Q1 recovery window.
set -euo pipefail

PY="${1:?Pass the existing A6000 training Python.}"
ROLL="${2:?Pass the prior q1-roll-search run directory.}"
DEEP="${3:?Pass the prior q1-deep-support run directory.}"
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
ROLL="$(realpath "$ROLL")"
DEEP="$(realpath "$DEEP")"
STARTS="$ROLL/search-starts.npz"
CANDIDATE="$ROLL/candidates/rank2_start1.npz"
DEEP_POLICY="$ROLL/deep/deep_support_policy.pt"
WARM_ACTOR="$DEEP/train/recovery_96.pt"
for input in "$STARTS" "$CANDIDATE" "$DEEP_POLICY" "$DEEP/train.npz" "$WARM_ACTOR"; do
  if [[ ! -s "$input" ]]; then
    printf 'Missing input %s\n' "$input" >&2
    exit 1
  fi
done

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
mkdir -p "$PWD/logs"
RUN="$(mktemp -d "$PWD/logs/q1-micro-lift.XXXXXX")"
XML=assets/q1_v3/xml/q1_v3_mc.xml
printf 'Q1 micro-lift run %s\n' "$RUN"
"$PY" -u -m supermimic.recovery_micro_starts --robot-xml "$XML" \
  --starts "$STARTS" --candidate "$CANDIDATE" --candidate-row 0 \
  --output-dir "$RUN/window"

status=0
timeout -s INT -k 15s 285s "$PY" -u -m torch.distributed.run \
  --standalone --nproc-per-node 8 --module supermimic.recovery_train \
  --robot-xml "$XML" --starts "$RUN/window/train.npz" --output-dir "$RUN/train" \
  --goal micro_lift --init-actor "$WARM_ACTOR" --fixed-action-std 0.10 \
  --device cuda --num-envs 512 --cpu-threads 1 --updates 120 --rollout-steps 32 \
  --episode-steps 400 --stand-steps 15 --epochs 2 --minibatches 4 \
  --save-interval 24 --max-wall-seconds 235 || status=$?
if ((status != 0 && status != 124)); then
  exit "$status"
fi
CKPT="$(find "$RUN/train" -maxdepth 1 -type f -name 'recovery_*.pt' | sort -V | tail -n 1)"
test -s "$CKPT"
"$PY" -u -m supermimic.recovery_micro_eval --robot-xml "$XML" \
  --starts "$STARTS" --candidate "$CANDIDATE" --candidate-row 0 \
  --heldout "$RUN/window/heldout.npz" --checkpoint "$CKPT" \
  --deep-starts "$DEEP/train.npz" --deep-checkpoint "$DEEP_POLICY" \
  --max-starts 6 --output "$RUN/eval.json" --trace-dir "$RUN/traces"
