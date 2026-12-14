#!/usr/bin/env bash
# v0.6 evaluation: the escalate router (answer fast without thinking; more room only if cut off),
# in both escalation modes, on the same questions as run_eval.sh (same seed, same N).
# Needs: mlx_lm.server on :8080, the release binary, the Python harness.
# Usage: FT=path/to/fullthrottle PY=path/to/python ./run_eval_v06.sh [N]
set -euo pipefail
cd "$(dirname "$0")"
N=${1:-20}
FT=${FT:-../../rust/target/release/fullthrottle}
PY=${PY:-python3}
OUT=${OUT:-results}
mkdir -p "$OUT"
for mode in extend think; do
  name="escalate_$mode"
  "$FT" proxy --upstream mlx --port 8090 --router escalate --escalate "$mode" > "$OUT/proxy_$name.log" 2>&1 &
  PID=$!
  sleep 2
  for ds in gsm8k math500-int; do
    echo "== $name / $ds"
    (cd ../../python && "$PY" -m fullthrottle bench --server http://127.0.0.1:8090/v1 \
        --model mlx-community/Qwen3.5-4B-4bit --preset qwen-think --dataset "$ds" \
        --limit "$N" --max-tokens 2048 --out "../experiments/smart_think/$OUT/${name}_${ds}.json")
  done
  kill $PID; wait $PID 2>/dev/null || true
done
echo "done: results in $OUT/ (per-request detail in proxy_escalate_*.log)"
