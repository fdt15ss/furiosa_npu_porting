#!/bin/bash
# Usage: ./run.sh [--force] [--render-only] [--no-dual] [--no-extra] [--dual-only] [--bench-only]
# Full pipeline (download BF16 + official FP8 -> checks -> FXB build -> NPU eval -> benchmarks -> RESULTS.md)
# in the conda env `porting`. Needs about 120 GB free in /root/.cache/qwen38_work (QWEN38_WORK) and one RNGD card.
# Runs in the foreground; ./start_bg.sh runs the same thing detached from the terminal.
set -euo pipefail
HERE=$(cd "$(dirname "$0")"; pwd)
ENV=${FURIOSA_ENV:-/root/miniconda3/envs/porting}
exec "$ENV/bin/python" -u "$HERE/run_full_qwen38.py" "$@"
