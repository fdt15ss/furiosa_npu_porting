#!/bin/bash
# Usage: ./run.sh [--force] [--render-only]
# Full pipeline (download -> FP8 -> CPU checks -> FXB build -> NPU eval -> benchmarks) in the conda env `porting`.
# Needs about 45 GB free in /root/.cache/qwen35_work (override with QWEN35_WORK) and one RNGD card.
set -euo pipefail
HERE=$(cd "$(dirname "$0")"; pwd)
ENV=${FURIOSA_ENV:-/root/miniconda3/envs/porting}
exec "$ENV/bin/python" -u "$HERE/run_full_qwen35.py" "$@"
