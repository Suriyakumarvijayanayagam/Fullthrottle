#!/usr/bin/env bash
# Smart-think evaluation: never-think vs always-think vs smart, same questions.
# Needs: mlx_lm.server running on :8080, the release binary, the Python harness.
# Usage: FT=path/to/fullthrottle PY=path/to/python ./run_eval.sh [N]
set -euo pipefail
cd "$(dirname "$0")"
N=${1:-20}
FT=${FT:-../../rust/target/release/fullthrottle}
PY=${PY:-python3}
OUT=${OUT:-results}
mkdir -p "$OUT"
for router in never smart always; do
  mode=$router; [ "$router" = smart ] && mode=model
  "$FT" proxy --upstream mlx --port 8090 --router "$mode" > "$OUT/proxy_$router.log" 2>&1 &
  PID=$!
  sleep 2
  for ds in gsm8k math500-int; do
    echo "== $router / $ds"
    (cd ../../python && "$PY" -m fullthrottle bench --server http://127.0.0.1:8090/v1 \
        --model mlx-community/Qwen3.5-4B-4bit --preset qwen-think --dataset "$ds" \
        --limit "$N" --max-tokens 2048 --out "../experiments/smart_think/$OUT/${router}_${ds}.json")
  done
  kill $PID; wait $PID 2>/dev/null || true
done
echo "done: results in $OUT/ (per-request routing and token detail in proxy_*.log)"
