#!/usr/bin/env bash
# Start a plain (no speculative decoding) vLLM server for one model on ONE GPU.
#   scripts/serve_single.sh <model_dir> <served_name> [extra vllm args...]
# Used by scripts/run_small.sh for the Qwen3-VL-2B / 8B base runs and the 1-GPU Qwen3.8-27B reference.
set -euo pipefail
MODEL=${1:?usage: serve_single.sh <model_dir> <served_name>}; NAME=${2:?}; shift 2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
source "$ROOT/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=${GPUS:-0}
exec vllm serve "$MODEL" --served-model-name "$NAME" --port "${PORT:-8000}" \
  --tensor-parallel-size 1 --max-model-len 16384 --gpu-memory-utilization "${GPU_UTIL:-0.90}" \
  --enable-prefix-caching --limit-mm-per-prompt '{"image":1,"video":0}' "$@"
