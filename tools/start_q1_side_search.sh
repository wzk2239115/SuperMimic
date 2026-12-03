#!/usr/bin/env bash
# Launch from the server clone that owns .venv-a6000; keep its checkout untouched.
set -euo pipefail

repo=$(git rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "${1:?supply a commit}^{commit}")
source_run=$(cd "${2:?supply the previous settling run}" && pwd -P)
python="$repo/.venv-a6000/bin/python"
test -x "$python" || { echo "找不到 $python" >&2; exit 1; }
test -s "$source_run/test.json" || { echo "找不到 $source_run/test.json" >&2; exit 1; }

short=${rev:0:10}
work="$(dirname "$repo")/SuperMimic-side-$short"
output="$source_run/side-search-$short"
if [[ ! -e "$work" ]]; then
  git -C "$repo" worktree add --detach "$work" "$rev"
fi
[[ "$(git -C "$work" rev-parse HEAD)" == "$rev" ]] || { echo "代码目录版本不同 $work" >&2; exit 1; }
mkdir -p "$output"
export PYTHONPATH="$work/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
nohup "$python" -u "$work/tools/search_q1_side_8gpu.py" \
  --source-run "$source_run" --run-dir "$output" >> "$output/console.log" 2>&1 < /dev/null &
echo "启动进程 $!，查看进度请复制下一行"
printf 'tail -f %q\n' "$output/console.log"
