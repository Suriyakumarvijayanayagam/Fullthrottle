#!/bin/bash
# Runs both arms (4096, then 8192) with the guards in PREREG.md. Safe to re-run: it resumes.
set -u
cd "$(dirname "$0")"
PY=${PY:-$HOME/projects/fullthrottle/.venv/bin/python}
mkdir -p results

pmset -g batt | grep -q "AC Power" || { echo "Not on AC power"; exit 1; }
free_gb=$(df -k / | awk 'NR==2 {printf "%d", $4*1024/1e9}')
[ "$free_gb" -ge 30 ] || { echo "Only $free_gb GB free (need 30)"; exit 1; }
[ "$(sysctl -n kern.memorystatus_vm_pressure_level)" -lt 4 ] || { echo "Memory pressure critical"; exit 1; }
echo "Preflight OK: AC, ${free_gb} GB free, $(sysctl -n vm.swapusage)"

"$PY" -m mlx_lm.server --model mlx-community/Qwen3.5-4B-4bit --port 8080 \
  --prompt-cache-size 0 --prefill-step-size 512 >> results/server.log 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
caffeinate -i -w $$ &

for _ in $(seq 120); do
  curl -sf http://127.0.0.1:8080/v1/models >/dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "Server exited; see results/server.log"; exit 1; }
  sleep 2
done
curl -sf http://127.0.0.1:8080/v1/models >/dev/null || { echo "Server not ready"; exit 1; }

for arm in 4096 8192; do
  "$PY" -I harness.py run --arm $arm --server-pid $SERVER || { echo "Arm $arm stopped (exit $?)"; exit 1; }
done
echo "Both arms finished"
