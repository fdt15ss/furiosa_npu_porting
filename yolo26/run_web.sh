#!/usr/bin/env bash
# Start the YOLO26n-seg web demo (FastAPI) and a public HTTPS tunnel to it.
#
# usage: ./run_web.sh [--env CONDA_ENV] [--python PATH] [--core N] [--tunnel NAME | --no-tunnel]
#
# Picking the Python interpreter (first match wins):
#   1. --python PATH  or  PYTHON_BIN=PATH
#   2. --env NAME     or  CONDA_ENV=NAME     (a conda env by name)
#   3. the conda env "yolo26" (default)
#   4. the currently active venv / conda env, then ./.venv, then python3 in PATH
#
# NPU core: --core N or YOLO26_NPU_CORE=N uses furiosa:N (npu4 = 0-7, npu5 = 8-15).
#   Default "auto": the first core no other process is using (furiosa-smi ps).
#
# Public link: --tunnel NAME or TUNNEL=NAME, one of
#   auto (default): pinggy, then localhost.run, then cloudflare; no install, uses ssh
#   pinggy | localhostrun | cloudflare | off  (--no-tunnel = off)
#   Free tunnels drop now and then (pinggy after 60 min); the script reconnects and
#   prints the new link. CLOUDFLARE_TUNNEL_TOKEN runs a named Cloudflare tunnel instead.
#
# Other settings (env vars): PORT (8000), HOST (0.0.0.0),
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
    -c|--core) YOLO26_NPU_CORE="$2"; shift 2 ;;
    -t|--tunnel) TUNNEL="$2"; shift 2 ;;
    --no-tunnel) TUNNEL=off; shift ;;
    -h|--help) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Error: unknown option $1 (see --help)" >&2; exit 1 ;;
  esac
done

PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-300}"
YOLO26_NPU_CORE="${YOLO26_NPU_CORE:-auto}"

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

# Choose the NPU core. furiosa:N is core N%8 of the (N/8)-th card in furiosa-smi order.
# A core another process holds fails with EBUSY / OutOfMemoryError at startup.
pick_core() {
  "$PYTHON_BIN" - "$1" <<'EOF'
import json, re, subprocess, sys
want = sys.argv[1]
PES = 8
def smi(*args):
    try:
        out = subprocess.run(["furiosa-smi", *args, "--format", "json"],
                             capture_output=True, text=True, timeout=30).stdout
        return json.loads(out or "[]")
    except Exception:
        return None
info, ps = smi("info"), smi("ps")
if not info or ps is None:
    print(want if want != "auto" else 0)
    print("Note: furiosa-smi unavailable, cannot check which NPU cores are free.", file=sys.stderr)
    sys.exit(0)
devs = [d["dev_name"] for d in info]
busy = {}  # furiosa index -> pid
for p in ps:
    dev, _, cores = p.get("dev_name", "").partition(":")
    if dev not in devs:
        continue
    nums = [int(n) for n in re.findall(r"\d+", cores)] or list(range(PES))
    # "npu4:[0, 7]" / "npu4:0-3" are core ranges; mark the whole span busy.
    span = range(min(nums), max(nums) + 1)
    for pe in span:
        busy[devs.index(dev) * PES + pe] = p.get("pid")
name = lambda i: f"furiosa:{i} ({devs[i // PES]} core {i % PES})"
if want != "auto":
    i = int(want)
    if i in busy:
        print(f"Warning: {name(i)} is in use by pid {busy[i]}; startup will likely fail. "
              f"Use --core auto to pick a free one.", file=sys.stderr)
    print(i)
    sys.exit(0)
free = [i for i in range(len(devs) * PES) if i not in busy]
if not free:
    print("Error: every NPU core is in use:", file=sys.stderr)
    subprocess.run(["furiosa-smi", "ps"], stdout=sys.stderr)
    sys.exit(1)
print(free[0])
if busy:
    print(f"Note: cores in use by other processes: {sorted(busy)}; picked {name(free[0])}.",
          file=sys.stderr)
EOF
}
if ! YOLO26_NPU_CORE="$(pick_core "$YOLO26_NPU_CORE")"; then
  exit 1
fi
export YOLO26_NPU_CORE

# Tunnel providers, tried in order until one hands out a URL.
case "$TUNNEL" in
  auto|1|yes|true) PROVIDERS=(pinggy localhostrun cloudflare) ;;
  pinggy) PROVIDERS=(pinggy) ;;
  localhostrun|localhost.run|lhr) PROVIDERS=(localhostrun) ;;
  cloudflare|cloudflared|cf) PROVIDERS=(cloudflare) ;;
  0|off|no|false|none) PROVIDERS=() ;;
  *) echo "Error: unknown tunnel '$TUNNEL' (auto, pinggy, localhostrun, cloudflare, off)" >&2; exit 1 ;;
esac
usable=()
for p in ${PROVIDERS[@]+"${PROVIDERS[@]}"}; do
  case "$p" in
    pinggy|localhostrun) command -v ssh >/dev/null 2>&1 && usable+=("$p") ;;
    cloudflare) command -v cloudflared >/dev/null 2>&1 && usable+=("$p") ;;
  esac
done
if [[ ${#PROVIDERS[@]} -gt 0 && ${#usable[@]} -eq 0 ]]; then
  echo "Note: no tunnel tool found (need ssh, or cloudflared for cloudflare); local only."
fi
PROVIDERS=(${usable[@]+"${usable[@]}"})

TUNNEL_DIR="$(mktemp -d)"
KNOWN_HOSTS="${XDG_CACHE_HOME:-$HOME/.cache}/yolo26_web/known_hosts"
mkdir -p "$(dirname "$KNOWN_HOSTS")"
SSH_OPTS=(-T -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$KNOWN_HOSTS"
          -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes)

tunnel_cmd() {
  case "$1" in
    pinggy) exec ssh "${SSH_OPTS[@]}" -p 443 -R "0:127.0.0.1:${PORT}" a.pinggy.io ;;
    localhostrun) exec ssh "${SSH_OPTS[@]}" -R "80:127.0.0.1:${PORT}" nokey@localhost.run ;;
    cloudflare) exec cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:${PORT}" ;;
  esac
}

tunnel_url() {
  local re
  case "$1" in
    pinggy) re='https://[A-Za-z0-9.-]*pinggy[A-Za-z0-9.-]*' ;;
    localhostrun) re='https://[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.lhr\.life' ;;
    cloudflare) re='https://[A-Za-z0-9-]+\.trycloudflare\.com' ;;
  esac
  grep -aoE "$re" "$2" 2>/dev/null | grep -vE '//(www\.|dashboard\.|admin\.|api\.)?(pinggy|localhost\.run|trycloudflare)' | head -1 || true
}

# Keep a tunnel up: on failure try the next provider, on a dropped tunnel reconnect.
run_tunnels() {
  local i=0 failed=0 n=${#PROVIDERS[@]}
  while :; do
    local p="${PROVIDERS[i]}" log="$TUNNEL_DIR/${PROVIDERS[i]}.log" url="" pid
    echo "Opening public tunnel via $p..."
    tunnel_cmd "$p" >"$log" 2>&1 </dev/null &
    pid=$!
    for _ in $(seq 1 30); do
      url="$(tunnel_url "$p" "$log")"
      [[ -n "$url" ]] && break
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if [[ -n "$url" ]]; then
      failed=0
      echo ""
      echo "=================================================================="
      echo "  Public URL ($p): $url"
      echo "=================================================================="
      echo ""
      wait "$pid" 2>/dev/null || true
      echo "Tunnel via $p closed; reconnecting (the link will change)..."
      sleep 2
    else
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
      echo "Tunnel via $p failed: $(tr -d '\r' <"$log" | sed 's/\x1b\[[0-9;?]*[a-zA-Z]//g' | grep -v '^\s*$' | tail -1)"
      i=$(( (i + 1) % n ))
      failed=$(( failed + 1 ))
      if (( failed % n == 0 )); then
        local backoff=$(( failed / n * 30 )); (( backoff > 300 )) && backoff=300
        echo "All tunnels failed; retrying in ${backoff}s..."
        sleep "$backoff"
      fi
    fi
  done
}

UVICORN_PID=""
TUNNEL_PID=""
# Kill a process and everything it started (tunnel loop -> ssh/cloudflared).
kill_tree() {
  # Stop the parent first so the reconnect loop cannot start a new tunnel.
  local kid kids
  kids="$(pgrep -P "$1" 2>/dev/null || true)"
  kill "$1" 2>/dev/null || true
  for kid in $kids; do kill_tree "$kid"; done
}
cleanup() {
  trap - EXIT INT TERM
  echo ""
  echo "Shutting down..."
  [[ -n "$TUNNEL_PID" ]] && kill_tree "$TUNNEL_PID"
  [[ -n "$UVICORN_PID" ]] && kill "$UVICORN_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  rm -rf "$TUNNEL_DIR"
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

if [[ -n "${CLOUDFLARE_TUNNEL_TOKEN:-}" ]] && command -v cloudflared >/dev/null 2>&1; then
  echo "Starting named Cloudflare Tunnel (URL is the hostname set in the Cloudflare dashboard)..."
  cloudflared tunnel --no-autoupdate run --token "$CLOUDFLARE_TUNNEL_TOKEN" &
  TUNNEL_PID=$!
elif [[ ${#PROVIDERS[@]} -gt 0 ]]; then
  run_tunnels &
  TUNNEL_PID=$!
fi

wait "$UVICORN_PID"
