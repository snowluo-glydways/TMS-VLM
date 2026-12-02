#!/usr/bin/env bash
# Before/after evaluation (after train.py has written ckpt/<name>/final):
#   base weights -> results/base_up2x ;  merge LoRA -> serve merged -> results/lora_up2x ;  metrics + vis
set -e
cd "$(dirname "$0")"; PY=../../.venv/bin/python
ADAPTER=${ADAPTER:-ckpt/r16/final}
MERGED=${MERGED:-../../models/Qwen3.8-27B-constellation-lora}
mkdir -p logs
wait_server() { sleep 20; until curl -sf localhost:8000/v1/models > /dev/null; do pgrep -f "[v]llm serve" > /dev/null || { echo "server died"; exit 1; }; sleep 5; done; }
stop_server() { pkill -f "[v]llm serve" || true; while pgrep -f "[v]llm serve" > /dev/null; do sleep 2; done; sleep 5; }
done_run() { [ -s results/$1/predictions.jsonl ] && [ $(wc -l < results/$1/predictions.jsonl) -ge 200 ]; }

while pgrep -f "[t]rain.py" > /dev/null; do sleep 30; done
[ -f $ADAPTER/adapter_model.safetensors ] || { echo "no adapter at $ADAPTER"; exit 1; }

if ! done_run base_up2x; then
  stop_server; setsid nohup ../../scripts/serve.sh baseline > logs/serve_base.log 2>&1 < /dev/null & wait_server
  $PY eval_cls.py detect --run base_up2x > logs/detect_base_up2x.log 2>&1
  stop_server
fi
[ -f $MERGED/MERGED_FROM.json ] || $PY merge.py $ADAPTER $MERGED > logs/merge.log 2>&1
if ! done_run lora_up2x; then
  stop_server; MODEL=$(realpath $MERGED) setsid nohup ../../scripts/serve.sh baseline > logs/serve_lora.log 2>&1 < /dev/null & wait_server
  $PY eval_cls.py detect --run lora_up2x > logs/detect_lora_up2x.log 2>&1
  stop_server
fi
$PY eval_cls.py evaluate > logs/evaluate.log
$PY eval_cls.py vis --run base_up2x; $PY eval_cls.py vis --run lora_up2x
echo ALL DONE
