#!/usr/bin/env bash
# Base (plain vLLM, no MTP / JEV) pedestrian detection with small Qwen VLMs on ONE GPU,
# same 194 frames / prompt / 1920-px input as the Qwen3.8-27B baseline:
#   qwen3vl_2b  Qwen/Qwen3-VL-2B-Instruct
#   qwen3vl_8b  Qwen/Qwen3-VL-8B-Instruct
#   q27b_1gpu   Qwen3.8-27B on the same single GPU (apples-to-apples latency reference)
# Then renders results/vis/<run>/ and builds docs/small/ (scripts/make_small_demo.py).
#   M2B=... M8B=... M27B=... STRIDE=15 scripts/run_small.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
source .venv/bin/activate
STRIDE=${STRIDE:-15}
M2B=${M2B:-models/Qwen3-VL-2B-Instruct}
M8B=${M8B:-models/Qwen3-VL-8B-Instruct}
M27B=${M27B:-models/Qwen3.8-27B}
mkdir -p logs results

start_server() {  # model_dir served_name extra...
  pkill -f "[v]llm serve" || true; sleep 10
  nohup scripts/serve_single.sh "$@" > "logs/serve_$2.log" 2>&1 &
  until curl -sf localhost:8000/v1/models > /dev/null; do
    pgrep -f "[v]llm serve|[s]erve_single" > /dev/null || { echo "server $2 died, see logs/serve_$2.log"; exit 1; }
    sleep 5
  done
  echo "server $2 ready"
}

run() {  # run_name model_dir extra-serve-args...
  local name=$1; shift
  [ -f "results/$name/summary.json" ] && { echo "skip $name (done)"; return; }
  start_server "$1" "$name" "${@:2}"
  python -m tms_vlm.detect --method baseline --out "results/$name" --stride "$STRIDE" --concurrency 1 \
    2>&1 | tee "logs/detect_$name.log"
  pkill -f "[v]llm serve" || true
}

run qwen3vl_2b "$M2B"
run qwen3vl_8b "$M8B"
run q27b_1gpu "$M27B" --reasoning-parser qwen3
for r in qwen3vl_2b qwen3vl_8b q27b_1gpu; do
  [ -d "results/vis/$r" ] || python -m tms_vlm.render --method "$r" --results "results/$r" --vis --dedup
done
python scripts/make_small_demo.py
