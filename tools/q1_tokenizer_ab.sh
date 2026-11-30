#!/usr/bin/env bash
# Compare the same checkpoint on the original and token-decoded Q1 references.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "Usage: bash tools/q1_tokenizer_ab.sh PATH_TO_CHECKPOINT" >&2
  exit 2
fi

checkpoint=$1
python=${SUPERMIMIC_PYTHON:-.venv-a6000/bin/python}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}

motions=datasets/train_50hz/motion_lafan/simple_motion
reference="$motions/walk1_subject2.npz"
out=$(mktemp -d "$(dirname "$checkpoint")/tokenizer-ab.XXXXXX")
echo "Checkpoint: $checkpoint"
echo "Results: $out"

"$python" -u -m supermimic motion-tokenizer train \
  "$motions/walk1_subject1.npz" "$motions/walk1_subject5.npz" \
  "$motions/walk4_subject1.npz" --steps 1000 --batch-size 32 \
  --device "${SUPERMIMIC_TOKENIZER_DEVICE:-cpu}" --output "$out/model.pt"
"$python" -u -m supermimic motion-tokenizer encode \
  --model "$out/model.pt" --input "$reference" --output "$out/tokens.npz"
"$python" -u -m supermimic motion-tokenizer decode \
  --model "$out/model.pt" --input "$out/tokens.npz" --output "$out/reconstructed.npz"

for label in original decoded; do
  motion=$reference
  if [[ $label == decoded ]]; then
    motion="$out/reconstructed.npz"
  fi
  echo "$label"
  "$python" -u -m supermimic play --checkpoint "$checkpoint" --motion "$motion" \
    --device cpu --viewer off --max-steps 1000 --output "$out/${label}_rollout.npz" \
    | tee "$out/${label}.log"
done
