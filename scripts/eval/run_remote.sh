#!/bin/sh
# Runs rag_eval.py locally against the vLLM servers on the Runpod pod.
# usage: POD_ID=... VLLM_API_KEY=... scripts/eval/run_remote.sh testset | run --variant baseline
: "${POD_ID:?set POD_ID}" "${VLLM_API_KEY:?set VLLM_API_KEY}"
export GEN_URL="https://${POD_ID}-8001.proxy.runpod.net/v1" JUDGE_URL="https://${POD_ID}-8002.proxy.runpod.net/v1" DEVICE=mps TOKENIZERS_PARALLELISM=false
exec uv run -q --python 3.12 --no-project --with-requirements scripts/eval/requirements.txt python scripts/eval/rag_eval.py "$@"
