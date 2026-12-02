#!/usr/bin/env bash
# JEV-trained LoRA (ckpt/r16_jev: json + box-only + verify tasks) -> merge -> MTP server ->
#   results/lorajev_mtp_up2x (JSON prompt, MTP)  and  results/lorajev_jev_up2x (JEV + MTP)
# (MTP with greedy decoding gives the same output as the plain server, so no separate plain run.)
set -e
cd "$(dirname "$0")"; PY=../../.venv/bin/python
ADAPTER=${ADAPTER:-ckpt/r16_jev/final}
MERGED=${MERGED:-../../models/Qwen3.8-27B-constellation-lora-jev}
wait_server() { sleep 20; until curl -sf localhost:8000/v1/models > /dev/null; do pgrep -f "[v]llm serve" > /dev/null || { echo "server died"; exit 1; }; sleep 5; done; }
stop_server() { pkill -f "[v]llm serve" || true; while pgrep -f "[v]llm serve" > /dev/null; do sleep 2; done; sleep 5; }
done_run() { [ -s results/$1/predictions.jsonl ] && [ $(wc -l < results/$1/predictions.jsonl) -ge 200 ]; }

while pgrep -f "[t]rain.py" > /dev/null; do sleep 30; done
[ -f $ADAPTER/adapter_model.safetensors ] || { echo "no adapter at $ADAPTER"; exit 1; }
[ -f $MERGED/MERGED_FROM.json ] || $PY merge.py $ADAPTER $MERGED > logs/merge_jev.log 2>&1
stop_server
MODEL=$(realpath $MERGED) setsid nohup ../../scripts/serve.sh mtp > logs/serve_lorajev_mtp.log 2>&1 < /dev/null &
wait_server
done_run lorajev_mtp_up2x || $PY eval_cls.py detect --method plain --run lorajev_mtp_up2x > logs/detect_lorajev_mtp_up2x.log 2>&1
done_run lorajev_jev_up2x || $PY eval_cls.py detect --method jev --run lorajev_jev_up2x > logs/detect_lorajev_jev_up2x.log 2>&1
stop_server
$PY eval_cls.py evaluate > logs/evaluate.log
for r in lorajev_mtp_up2x lorajev_jev_up2x; do $PY eval_cls.py vis --run $r; done
echo ALL DONE
