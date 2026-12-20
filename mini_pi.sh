#!/bin/bash
# Prefer an explicit interpreter, then a project environment, then the original local setup.
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-}" in
    collect_reacher.py|evaluate_reacher.py|check_reacher_feedback.py)
        runtime="${MINI_PI_MUJOCO_PYTHON:-$PWD/.sim/bin/python}"
        if [ ! -x "$runtime" ] && [ -z "${MINI_PI_MUJOCO_PYTHON:-}" ]; then
            runtime="$HOME/Projects/mujoco-lab/.venv/bin/python"
        fi
        modules="numpy, gymnasium, mujoco" ;;
    *)
        runtime="${MINI_PI_PYTHON:-$PWD/.venv/bin/python}"
        if [ ! -x "$runtime" ] && [ -z "${MINI_PI_PYTHON:-}" ]; then
            runtime="$HOME/Documents/ChatGPT/CS336/.venv/bin/python"
        fi
        modules="numpy" ;;
esac
if [ ! -x "$runtime" ]; then runtime=python3; fi
if ! "$runtime" -B -c "import $modules" 2>/dev/null; then
    echo "当前环境缺少 $modules。请按 README.md 选择 Python 环境。" >&2
    exit 1
fi
if [ "$#" = 0 ]; then set -- monitor_network.py; fi
exec "$runtime" -B "$@"
