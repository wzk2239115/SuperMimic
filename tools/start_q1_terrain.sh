#!/usr/bin/env bash
# Bootstrap a pinned checkout from the notebook's existing server clone.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "${1:?supply a revision}^{commit}")
sentence=${2:?supply a task sentence}
shift 2
python="$repo/.venv-a6000/bin/python"
[[ -x "$python" ]] || { echo "找不到 $python" >&2; exit 1; }
work="$(dirname "$repo")/SuperMimic-terrain-${rev:0:10}"
if [[ ! -e "$work" ]]; then git -C "$repo" worktree add --detach "$work" "$rev"; fi
[[ "$(git -C "$work" rev-parse HEAD)" == "$rev" ]] || { echo "代码版本不一致 $work" >&2; exit 1; }
key=$(printf '%s\0' "$sentence" "$@" | sha256sum | cut -c1-12)
output="$(dirname "$repo")/q1-terrain-runs/${rev:0:10}-$key"
mkdir -p "$output"
export PYTHONPATH="$work/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable
nohup "$python" -u -m supermimic terrain --task "$sentence" --run-dir "$output" "$@" >>"$output/console.log" 2>&1 </dev/null &
echo "启动进程 $!，运行目录 $output"
printf 'tail -f %q\n' "$output/console.log"
