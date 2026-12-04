#!/usr/bin/env bash
# Start the YOLO26n-seg web demo (FastAPI) and, if available, a Cloudflare tunnel.
#
# usage: ./run_web.sh [--env CONDA_ENV] [--python PATH] [--no-tunnel]
#
# Picking the Python interpreter (first match wins):
#   1. --python PATH  or  PYTHON_BIN=PATH
#   2. --env NAME     or  CONDA_ENV=NAME     (a conda env by name)
#   3. the conda env "yolo26" (default)
#   4. the currently active venv / conda env, then ./.venv, then python3 in PATH
#
# Other settings (env vars): PORT (8000), HOST (0.0.0.0), YOLO26_NPU_CORE (0),
#   TUNNEL=auto|1|0 (auto: start a tunnel only if cloudflared is installed),
#   CLOUDFLARE_TUNNEL_TOKEN (named tunnel instead of a Quick Tunnel),
#   STARTUP_TIMEOUT seconds to wait for the server (300).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DEFAULT_CONDA_ENV="yolo26"
PYTHON_BIN="${PYTHON_BIN:-}"
CONDA_ENV="${CONDA_ENV:-}"
TUNNEL="${TUNNEL:-auto}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -e|--env) CONDA_ENV="$2"; shift 2 ;;
    -p|--python) PYTHON_BIN="$2"; shift 2 ;;
    --no-tunnel) TUNNEL=0; shift ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Error: unknown option $1 (see --help)" >&2; exit 1 ;;
  esac
done

PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
export YOLO26_NPU_CORE="${YOLO26_NPU_CORE:-0}"

# Print the python of conda env $1, or nothing if there is no such env.
conda_env_python() {
  local name="$1" base=""
  if command -v conda >/dev/null 2>&1; then
    base="$(conda info --base 2>/dev/null || true)"
  fi
  for root in ${base:+"$base"} "${CONDA_EXE:+$(dirname "$(dirname "$CONDA_EXE")")}" \
              "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" /opt/conda; do
    [[ -n "$root" ]] || continue
    if [[ "$name" == "base" && -x "$root/bin/python" ]]; then
      echo "$root/bin/python"; return
    fi
    if [[ -x "$root/envs/$name/bin/python" ]]; then
      echo "$root/envs/$name/bin/python"; return
    fi
  done
  # Also handle envs created with an explicit prefix that conda knows about.
  if command -v conda >/dev/null 2>&1; then
    local prefix
    prefix="$(conda env list 2>/dev/null | awk -v n="$name" '$1 == n {print $NF}')"
    [[ -n "$prefix" && -x "$prefix/bin/python" ]] && echo "$prefix/bin/python"
  fi
  return 0
}

if [[ -n "$PYTHON_BIN" ]]; then
  PY_SOURCE="PYTHON_BIN"
elif [[ -n "$CONDA_ENV" ]]; then
  PYTHON_BIN="$(conda_env_python "$CONDA_ENV")"
  if [[ -z "$PYTHON_BIN" ]]; then
    echo "Error: conda env '$CONDA_ENV' not found (conda env list)" >&2
    exit 1
  fi
  PY_SOURCE="conda env $CONDA_ENV"
elif PYTHON_BIN="$(conda_env_python "$DEFAULT_CONDA_ENV")" && [[ -n "$PYTHON_BIN" ]]; then
  PY_SOURCE="conda env $DEFAULT_CONDA_ENV"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
  PYTHON_BIN="$VIRTUAL_ENV/bin/python"; PY_SOURCE="active venv"
elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
  PYTHON_BIN="$CONDA_PREFIX/bin/python"; PY_SOURCE="active conda env ${CONDA_DEFAULT_ENV:-}"
elif [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"; PY_SOURCE=".venv"
else
  PYTHON_BIN="$(command -v python3 || true)"; PY_SOURCE="python3 in PATH"
fi

if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]] && ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Error: no usable Python found (tried: ${PYTHON_BIN:-none}). Set PYTHON_BIN or CONDA_ENV." >&2
  exit 1
fi
echo "Python: $PYTHON_BIN ($PY_SOURCE, $("$PYTHON_BIN" -V 2>&1))"

# Fail early with a clear message instead of a traceback halfway through startup.
# torch must be imported before furiosa.torch, or libc10.so is not found.
if ! "$PYTHON_BIN" - <<'EOF'
import importlib, sys
mods = ["torch", "furiosa.torch", "ultralytics", "cv2", "fastapi", "uvicorn", "multipart"]
missing = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        missing.append(f"  {m}: {type(e).__name__}: {e}")
if missing:
    print("Error: this Python cannot import:", *missing, sep="\n", file=sys.stderr)
    print("Install with: <python> -m pip install -r requirements.txt", file=sys.stderr)
    sys.exit(1)
EOF
then
  exit 1
fi

case "$TUNNEL" in
  auto)
    if command -v cloudflared >/dev/null 2>&1; then TUNNEL=1; else
      echo "Note: cloudflared not found in PATH, starting without a tunnel (local only)."
      TUNNEL=0
    fi ;;
  1|yes|true)
    if ! command -v cloudflared >/dev/null 2>&1; then
      echo "Error: TUNNEL=$TUNNEL but cloudflared not found in PATH" >&2
      exit 1
    fi
    TUNNEL=1 ;;
  *) TUNNEL=0 ;;
esac

UVICORN_PID=""
CF_PID=""
cleanup() {
  trap - EXIT INT TERM
  echo ""
  echo "Shutting down..."
  [[ -n "$CF_PID" ]] && kill "$CF_PID" 2>/dev/null || true
  [[ -n "$UVICORN_PID" ]] && kill "$UVICORN_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting YOLO26n-seg FastAPI server on http://${HOST}:${PORT} (NPU core furiosa:${YOLO26_NPU_CORE})..."
"$PYTHON_BIN" -m uvicorn web_server:app --host "$HOST" --port "$PORT" &
UVICORN_PID=$!

# Model load + NPU warmup happens before the server answers, so this can take a while.
ready=0
for _ in $(seq 1 "$STARTUP_TIMEOUT"); do
  if ! kill -0 "$UVICORN_PID" 2>/dev/null; then
    echo "Error: server exited during startup (see log above)" >&2
    UVICORN_PID=""
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/api/health" >/dev/null 2>&1; then
    ready=1; break
  fi
  sleep 1
done
if [[ "$ready" != 1 ]]; then
  echo "Error: server not healthy after ${STARTUP_TIMEOUT}s" >&2
  exit 1
fi
echo "Server ready: http://127.0.0.1:${PORT}"

if [[ "$TUNNEL" == 1 ]]; then
  if [[ -n "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]]; then
    echo "Starting named Cloudflare Tunnel..."
    cloudflared tunnel --no-autoupdate run --token "$CLOUDFLARE_TUNNEL_TOKEN" &
  else
    echo "Starting Cloudflare Quick Tunnel (HTTPS)..."
    cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" &
  fi
  CF_PID=$!
fi

wait "$UVICORN_PID"
