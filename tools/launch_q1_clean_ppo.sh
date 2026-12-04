#!/usr/bin/env bash
set -euo pipefail
repo="$(git rev-parse --show-toplevel)"
rev="$(git rev-parse --verify "${1:-FETCH_HEAD}^{commit}")"
root="$(dirname "$repo")"
old="$root/q1-floor-runs/q1-robust-61bf498fd0"
# This is the same experiment as c423ab7c38. Reuse its checkpoints and job lock.
work="$root/q1-floor-runs/q1-clean-ppo-c423ab7c38"
code="$root/SuperMimic-clean-ppo-${rev:0:10}"
python="$repo/.venv-a6000/bin/python"
test -x "$python"
test -s "$old/train/recipe.json" || { echo "缺少父策略记录 $old/train/recipe.json"; exit 1; }
mkdir -p "$work"
exec 9>>"$work/launch.lock"
if ! flock -n 9; then
  # Upgrade a queued c423ab7 launcher only. An active learner keeps ownership.
  if "$python" - "$work" "$old" <<'PY'
import sys
from pathlib import Path
import psutil

work, old = map(Path, sys.argv[1:])
if (work / "paired-clean-test.json").is_file():
    print("训练和复验已完成", work / "paired-clean-test.json")
    sys.exit(0)
for proc in psutil.process_iter(["name"]):
    if proc.info["name"] != "flock":
        continue
    try:
        argv = proc.cmdline()
        if not argv or argv[1:] != ["-x", "8"]:
            continue
        parent = proc.parent()
        args = parent.cmdline() if parent else []
        if ("--run-dir", str(work)) not in zip(args, args[1:]):
            continue
        fds = Path("/proc") / str(proc.pid) / "fd"
        if not ((fds / "8").samefile(old / "launch.lock")
                and (fds / "9").samefile(work / "launch.lock")):
            continue
        proc.terminate()
        print("已解除旧启动器的排队，接续同一个 PPO 任务。")
        sys.exit(10)
    except (psutil.NoSuchProcess, psutil.AccessDenied, FileNotFoundError, PermissionError):
        continue
logs = sorted(work.glob("attempt-*/learner.log"), key=lambda p: p.stat().st_mtime)
if logs:
    print("本次 PPO 已提交过训练进程。最新训练日志：", logs[-1])
    print(f"tail -n 3 -f '{logs[-1]}'")
elif not (work / "development.npz").exists():
    print("现有 PPO 启动器正在运行，开发姿态库尚未写完。")
elif not (work / "test.npz").exists():
    print("开发姿态库已就绪，独立测试姿态库尚未写完。")
else:
    print("两份姿态库已就绪，现有 PPO 启动器正在运行。")
print("总日志：", work / "console.log")
PY
  then
    exit 0
  else
    rc=$?
    [[ $rc -eq 10 ]] || exit "$rc"
    flock -w 3 9 || { echo "原启动器仍持有本次任务锁，请查看 $work/console.log" >&2; exit 1; }
  fi
fi
if [[ -s "$work/paired-clean-test.json" ]]; then cat "$work/paired-clean-test.json"; exit 0; fi
if [[ ! -d "$code" ]]; then git worktree add --detach "$code" "$rev"; fi
[[ "$(git -C "$code" rev-parse HEAD)" == "$rev" ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$code/src:$code/tools${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "启动 PPO，读取父策略并准备固定姿态。" >>"$work/console.log"
nohup "$python" -u "$code/tools/train_q1_clean_ppo.py" \
  --source-run "$old/train" --run-dir "$work" --hours 8 </dev/null >>"$work/console.log" 2>&1 &
echo "已提交 PID $!，看进度：tail -f '$work/console.log'"
