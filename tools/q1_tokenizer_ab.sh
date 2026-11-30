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
  --joint-position-weight "${SUPERMIMIC_JOINT_POSITION_WEIGHT:-4}" \
  --joint-velocity-weight "${SUPERMIMIC_JOINT_VELOCITY_WEIGHT:-0.25}" \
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

"$python" - "$out" <<'PYTHON' | tee "$out/joint-errors.jsonl"
import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
with np.load(out / "original_rollout.npz") as a, np.load(out / "decoded_rollout.npz") as b:
    n = min(len(a["qpos"]), len(b["qpos"]))
    ref = a["reference_qpos"][:n, 7:]
    fps = float(a["fps"].item())
    names = a["robot_joint_names"]
    for label, qpos in (
        ("original_policy", a["qpos"]),
        ("tokenizer_only", b["reference_qpos"]),
        ("decoded_policy", b["qpos"]),
    ):
        error = np.rad2deg(qpos[:n, 7:] - ref)
        per_joint = np.sqrt(np.mean(error**2, axis=0))
        velocity = fps * np.diff(error, axis=0)
        worst = np.argsort(per_joint)[-3:][::-1]
        print(json.dumps({
            "case": label,
            "frames": n,
            "joint_rmse_deg": round(float(np.sqrt(np.mean(per_joint**2))), 2),
            "joint_velocity_rmse_deg_s": (
                round(float(np.sqrt(np.mean(velocity**2))), 2) if n > 1 else None
            ),
            "top_joints": {str(names[i]): round(float(per_joint[i]), 2) for i in worst},
        }))
PYTHON
