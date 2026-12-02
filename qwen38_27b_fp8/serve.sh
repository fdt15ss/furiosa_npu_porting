#!/usr/bin/env bash
# Serve Qwen3.8-27B-FP8 with furiosa-llm (OpenAI-compatible API) on two RNGD cards as TP2.
#   ./serve.sh            foreground
#   ./serve.sh bg         detached (survives closing the session); log bench_logs/serve.out, pid bench_logs/serve.pid
#   stop: kill -- -$(cat bench_logs/serve.pid)
# Env: PORT (8001), DEVICES (npu:4,npu:5), FXB (the 2-card tp16 FXB). For one card: DEVICES=npu:4 FXB=".../qwen38-27b-1card-sdk5-p256.fxb"
if [ "${BASH_SOURCE[0]}" != "$0" ]; then
  # Sourcing (". serve.sh") would exec furiosa-llm in place of your shell; run it as ./serve.sh instead.
  echo "run ./serve.sh (or ./serve.sh bg), do not source it" >&2
  return 1
fi
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8001}"
DEVICES="${DEVICES:-npu:4,npu:5}"
FXB="${FXB:-$HERE/_fxb & compile/qwen38-27b-2card-tp16-sdk5-p256.fxb}"
MODEL="${MODEL:-/root/.cache/qwen38_work/fp8}"

if [ "${1:-}" = bg ]; then
  mkdir -p "$HERE/bench_logs"
  setsid nohup "$0" > "$HERE/bench_logs/serve.out" 2>&1 < /dev/null &
  echo $! > "$HERE/bench_logs/serve.pid"
  echo "started pid $(cat "$HERE/bench_logs/serve.pid"), log $HERE/bench_logs/serve.out"
  exit 0
fi

source /root/miniconda3/etc/profile.d/conda.sh
conda activate porting
# max-io-memory-mb is required (the engine panics on this hybrid model without it); decode-batching
# profiling and NPU sampling are off, as in the benchmarks.
exec furiosa-llm serve "$MODEL" \
  --fxb "$FXB" \
  --devices "$DEVICES" \
  --served-model-name Qwen3.8-27B-FP8 \
  --host 0.0.0.0 --port "$PORT" \
  --max-model-len 2048 \
  --max-io-memory-mb 4096 \
  --no-profile-guided-decode-batching \
  --no-enable-npu-sampling \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
