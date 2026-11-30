#!/usr/bin/env bash
# Run a bounded 8-rank recovery training smoke and a held-out CPU evaluation.
set -euo pipefail

PY="${1:?Pass the absolute path to the existing A6000 training Python.}"
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1

mkdir -p "$PWD/logs"
RUN="$(mktemp -d "$PWD/logs/q1-recovery-ppo-smoke.XXXXXX")"
XML=assets/q1_v3/xml/q1_v3_mc.xml
echo "Recovery run: $RUN"
"$PY" tools/generate_q1_recovery_starts.py --seed 0 --per-mode 8 \
  --include-curriculum --output "$RUN/train.npz"
"$PY" tools/generate_q1_recovery_starts.py --seed 1 --per-mode 8 \
  --include-curriculum --output "$RUN/heldout.npz"
timeout -s INT -k 20s 300s "$PY" -u -m torch.distributed.run \
  --standalone --nproc-per-node 8 --module supermimic.recovery_train \
  --robot-xml "$XML" --starts "$RUN/train.npz" --output-dir "$RUN/train" \
  --device cuda --num-envs 512 --cpu-threads 1 --updates 16 \
  --rollout-steps 32 --episode-steps 160 --upright-updates 2 --crouch-updates 2 \
  --epochs 2 --minibatches 4 --save-interval 8 --max-wall-seconds 240 --balance-imitation
CKPT="$(find "$RUN/train" -maxdepth 1 -type f -name 'recovery_*.pt' | sort -V | tail -n 1)"
test -s "$CKPT"
"$PY" -u -m supermimic recovery-eval \
  --robot-xml "$XML" --starts "$RUN/heldout.npz" --checkpoint "$CKPT" \
  --output "$RUN/eval.json" --num-envs 16 --cpu-threads 4
