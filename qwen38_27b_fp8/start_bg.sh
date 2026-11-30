#!/bin/bash
# Start run.sh detached (setsid + nohup): it keeps running after the SSH / Claude session closes and the
# client PC is turned off. Output: bench_logs/runner.out, step logs: bench_logs/*.log, PID: bench_logs/runner.pid.
# Check:  tail -f bench_logs/master.log      Stop:  kill -- -$(cat bench_logs/runner.pid)
set -euo pipefail
HERE=$(cd "$(dirname "$0")"; pwd)
mkdir -p "$HERE/bench_logs"
if [ -f "$HERE/bench_logs/runner.pid" ] && kill -0 "$(cat "$HERE/bench_logs/runner.pid")" 2>/dev/null; then
  echo "already running: pid $(cat "$HERE/bench_logs/runner.pid")"; exit 1
fi
setsid nohup "$HERE/run.sh" "$@" > "$HERE/bench_logs/runner.out" 2>&1 < /dev/null &
echo $! > "$HERE/bench_logs/runner.pid"
echo "started pid $(cat "$HERE/bench_logs/runner.pid"); log: $HERE/bench_logs/master.log"
