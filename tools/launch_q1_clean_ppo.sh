#!/usr/bin/env bash
set -euo pipefail
repo="$(git rev-parse --show-toplevel)"
rev="$(git rev-parse --verify "${1:-FETCH_HEAD}^{commit}")"
root="$(dirname "$repo")"
old="$root/q1-floor-runs/q1-robust-61bf498fd0"
work="$root/q1-floor-runs/q1-clean-ppo-${rev:0:10}"
code="$root/SuperMimic-clean-ppo-${rev:0:10}"
python="$repo/.venv-a6000/bin/python"
test -x "$python"
test -s "$old/train/recipe.json" || { echo "缺少父策略记录 $old/train/recipe.json"; exit 1; }
mkdir -p "$work"
exec 9>>"$work/launch.lock"
if ! flock -n 9; then echo "任务已经提交，日志 $work/console.log"; exit 0; fi
if [[ -s "$work/paired-clean-test.json" ]]; then cat "$work/paired-clean-test.json"; exit 0; fi
if [[ ! -d "$code" ]]; then git worktree add --detach "$code" "$rev"; fi
[[ "$(git -C "$code" rev-parse HEAD)" == "$rev" ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$code/src:$code/tools${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nohup bash -c '
  set -eu
  exec 8>>"$1"
  shift
  echo "等待上一轮八卡搜索释放设备"
  flock -x 8
  exec "$@"
' _ "$old/launch.lock" "$python" -u "$code/tools/train_q1_clean_ppo.py" \
  --source-run "$old/train" --run-dir "$work" --hours 8 </dev/null >>"$work/console.log" 2>&1 &
echo "已提交 PID $!，看进度：tail -f '$work/console.log'"
