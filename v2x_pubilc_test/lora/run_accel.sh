#!/usr/bin/env bash
# Acceleration methods, no retraining: MTP speculative decoding and JEV-style (+MTP), for base and LoRA-merged weights.
#   results/{base,lora}_mtp_up2x  : same prompt/output as *_up2x, MTP server   (greedy -> same output, faster)
#   results/{base,lora}_jev_up2x  : box-only output + parallel 1-token 3-way verify, MTP server
set -e
cd "$(dirname "$0")"; PY=../../.venv/bin/python
MERGED=${MERGED:-../../models/Qwen3.8-27B-constellation-lora}
wait_server() { sleep 20; until curl -sf localhost:8000/v1/models > /dev/null; do pgrep -f "[v]llm serve" > /dev/null || { echo "server died"; exit 1; }; sleep 5; done; }
stop_server() { pkill -f "[v]llm serve" || true; while pgrep -f "[v]llm serve" > /dev/null; do sleep 2; done; sleep 5; }
done_run() { [ -s results/$1/predictions.jsonl ] && [ $(wc -l < results/$1/predictions.jsonl) -ge 200 ]; }

for w in base lora; do
  done_run ${w}_mtp_up2x && done_run ${w}_jev_up2x && continue
  stop_server
  if [ $w = base ]; then M=""; else M=$(realpath $MERGED); fi
  MODEL=${M:-$(realpath ../../models/Qwen3.8-27B)} setsid nohup ../../scripts/serve.sh mtp > logs/serve_${w}_mtp.log 2>&1 < /dev/null &
  wait_server
  done_run ${w}_mtp_up2x || $PY eval_cls.py detect --method plain --run ${w}_mtp_up2x > logs/detect_${w}_mtp_up2x.log 2>&1
  done_run ${w}_jev_up2x || $PY eval_cls.py detect --method jev --run ${w}_jev_up2x > logs/detect_${w}_jev_up2x.log 2>&1
done
stop_server
$PY eval_cls.py evaluate > logs/evaluate.log
for r in base_mtp_up2x base_jev_up2x lora_mtp_up2x lora_jev_up2x; do $PY eval_cls.py vis --run $r; done
echo ALL DONE
