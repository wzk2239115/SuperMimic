#!/usr/bin/env bash
# Run from the existing SuperMimic-a6000 checkout after fetching this revision.
set -euo pipefail
repo="$(git rev-parse --show-toplevel)"
rev="$(git rev-parse --verify "${1:-FETCH_HEAD}^{commit}")"
base="$(dirname "$repo")"
python="$repo/.venv-a6000/bin/python"
short="${rev:0:10}"
code="$base/SuperMimic-clean-$short"
work="$base/q1-floor-runs/q1-clean-8h-$short"
src="$base/q1-floor-runs/q1-settle-8h-0096265/side-search-b0871645b3"
test -x "$python" || { echo "缺少训练环境 $python" >&2; exit 1; }
test -s "$src/selected-controller.json" || { echo "缺少原控制器 $src" >&2; exit 1; }
mkdir -p "$work"
exec 9>"$work/launch.lock"
flock -n 9 || { echo "任务正在启动 $work"; exit 0; }
if [[ -s "$work/clean-traces.zip" ]]; then
  echo "已完成 $work/paired-clean-test.json"
  exit 0
fi
if [[ -f "$work/pid" ]] && pid="$(cat "$work/pid")" && [[ -r /proc/$pid/cmdline ]] && grep -aqF "$work" "/proc/$pid/cmdline"; then
  echo "任务运行中，日志 $work/console.log"
  exit 0
fi
if [[ ! -d "$code" ]]; then
  git worktree add --detach "$code" "$rev"
fi
[[ "$(git -C "$code" rev-parse HEAD)" == "$rev" ]] || { echo "代码版本冲突 $code" >&2; exit 1; }
"$python" -c 'import torch; n=torch.cuda.device_count(); print("CUDA GPUs:", n); raise SystemExit(0 if n >= 8 else 1)'
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$code/src:$code/tools${PYTHONPATH:+:$PYTHONPATH}"
nohup "$python" -u "$code/tools/search_q1_clean_8gpu.py" --source-run "$src" --run-dir "$work" --hours 8 < /dev/null >> "$work/console.log" 2>&1 9>&- &
echo "$!" > "$work/pid"
echo "已提交后台任务 PID $!，日志 $work/console.log"
echo "查看进度  tail -f '$work/console.log'"
