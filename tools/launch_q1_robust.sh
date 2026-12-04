#!/usr/bin/env bash
# Fetch this revision in the original A6000 checkout, then run bench or train.
set -euo pipefail
mode="${1:-bench}"
case "$mode" in bench|train) ;; *) echo "用法：bench 或 train" >&2; exit 2;; esac
repo="$(git rev-parse --show-toplevel)"
rev="$(git rev-parse --verify "${2:-FETCH_HEAD}^{commit}")"
base="$(dirname "$repo")"
python="$repo/.venv-a6000/bin/python"
code="$base/SuperMimic-robust-${rev:0:10}"
parent="$base/q1-floor-runs/q1-robust-${rev:0:10}"
work="$parent/$mode"
src="$base/q1-floor-runs/q1-clean-8h-85de9b5799"
test -s "$src/clean-traces.zip" || src="$base/q1-floor-runs/q1-settle-8h-0096265/side-search-b0871645b3"
test -x "$python" || { echo "缺少环境 $python" >&2; exit 1; }
mkdir -p "$work"
exec 9>"$parent/launch.lock"
flock -n 9 || { echo "已有任务运行中 $parent"; exit 1; }
if [[ ! -d "$code" ]]; then git worktree add --detach "$code" "$rev"; fi
[[ "$(git -C "$code" rev-parse HEAD)" == "$rev" ]] || { echo "代码版本不匹配 $code" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$code/src:$code/tools${PYTHONPATH:+:$PYTHONPATH}"
report="$parent/bench/throughput.json"
if [[ "$mode" == bench ]]; then
  "$python" -u "$code/tools/bench_q1_clean.py" --source-run "$src" --run-dir "$work" 2>&1 | tee -a "$work/console.log"
else
  [[ -s "$report" && -s "$parent/bench/physics-check.json" ]] || { echo "先完成 bench 短测" >&2; exit 1; }
  if [[ -s "$work/clean-traces.zip" ]]; then echo "已完成 $work/paired-clean-test.json"; exit 0; fi
  width="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["recommended_worlds_per_gpu"])' "$report")"
  src="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["recipe"]["source_run"])' "$report")"
  [[ "$width" =~ ^(768|1536|3072)$ ]] || { echo "短测未选出八卡配置" >&2; exit 1; }
  # Four ranks evaluate each physics step; every candidate sees both steps.
  nohup "$python" -u "$code/tools/search_q1_clean_8gpu.py" --robust --per-class 8 --candidates "$((width * 4 / 48))" --source-run "$src" --run-dir "$work" --hours 8 </dev/null >>"$work/console.log" 2>&1 &
  echo "已提交 PID $!，每卡 $width 个环境。查看进度  tail -f '$work/console.log'"
fi
