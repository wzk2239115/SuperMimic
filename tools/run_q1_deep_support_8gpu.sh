#!/usr/bin/env bash
# Train the supported-deep-crouch bridge and evaluate each depth band.
set -euo pipefail

PY="${1:?Pass the existing A6000 training Python.}"
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1

mkdir -p "$PWD/logs"
RUN="$(mktemp -d "$PWD/logs/q1-deep-support.XXXXXX")"
XML=assets/q1_v3/xml/q1_v3_mc.xml
echo "Deep-support run: $RUN"
for split in train heldout; do
  seed=0
  if [[ "$split" == heldout ]]; then seed=1; fi
  "$PY" -u tools/generate_q1_deep_support.py --seed "$seed" --per-band 2 \
    --output "$RUN/$split.npz"
done

timeout -s INT -k 20s 300s "$PY" -u -m torch.distributed.run \
  --standalone --nproc-per-node 8 --module supermimic.recovery_train \
  --robot-xml "$XML" --starts "$RUN/train.npz" --output-dir "$RUN/train" \
  --goal crouch --start-class low_support --crouch-balance-weight 0.30 \
  --device cuda --num-envs 512 --cpu-threads 1 --updates 96 \
  --episode-steps 250 --stand-steps 5 --rollout-steps 32 \
  --epochs 2 --minibatches 4 --save-interval 24 --max-wall-seconds 240

CKPT="$(find "$RUN/train" -maxdepth 1 -type f -name 'recovery_*.pt' | sort -V | tail -n 1)"
test -s "$CKPT"
"$PY" -u -m supermimic recovery-eval \
  --robot-xml "$XML" --starts "$RUN/heldout.npz" --checkpoint "$CKPT" \
  --output "$RUN/eval.json" --num-envs 16 --cpu-threads 4
