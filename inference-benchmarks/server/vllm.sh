#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${MCOT_VLLM_GPU:-0}" VLLM_USE_V1=0 VLLM_ATTENTION_BACKEND=XFORMERS
args=()
if [[ -n ${MCOT_MODEL_REVISION:-} ]]; then
    args+=(--revision "$MCOT_MODEL_REVISION")
fi
if [[ ${MCOT_BENCHMARK:-0} == 1 ]]; then
    args+=(--generation-config vllm --no-enable-prefix-caching --disable-mm-preprocessor-cache --enable-prompt-tokens-details)
fi
exec .venvs/vllm/bin/vllm serve "${MCOT_MODEL_NAME:-hfl/Qwen2.5-VL-3B-Instruct-GPTQ-Int4}" \
    --host "${MCOT_VLLM_HOST:-127.0.0.1}" --port 8001 --dtype half --quantization gptq --enforce-eager \
    --max-model-len 2048 --max-num-seqs "${MCOT_BATCH_SIZE:-2}" \
    --gpu-memory-utilization "${MCOT_VLLM_GPU_MEMORY_UTILIZATION:?Use server/run.sh}" \
    --limit-mm-per-prompt '{"image":1,"video":0}' --mm-processor-kwargs '{"max_pixels":262144}' "${args[@]}"
