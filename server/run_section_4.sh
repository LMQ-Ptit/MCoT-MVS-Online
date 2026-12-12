#!/usr/bin/env bash
set -euo pipefail
umask 077

cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/.."
export MCOT_DATA_DIR="${MCOT_DATA_DIR:-/workspace/mcot-data}"
export MCOT_RESULTS_DIR="${MCOT_RESULTS_DIR:-/workspace/mcot-results}"
export HF_HOME="${MCOT_HF_HOME:-/workspace/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export XDG_CACHE_HOME="${MCOT_XDG_CACHE_HOME:-/workspace/mcot-cache}"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export MCOT_BATCH_SIZE=4 MCOT_BENCHMARK=0
unset MCOT_RAM_CHECKPOINT MCOT_SAM_CHECKPOINT

mkdir -p -- "$MCOT_RESULTS_DIR"
export MCOT_RESULTS_DIR
MCOT_RESULTS_DIR=$(mktemp -d "$MCOT_RESULTS_DIR/section-4-$(date -u +%Y%m%d-%H%M%S)-XXXXXX")
{
    date -u --iso-8601=seconds
    git rev-parse HEAD
    git status --short
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
    printf 'model=%s\nsplit=val\nbatch=4\n' "${MCOT_MODEL_NAME:-hfl/Qwen2.5-VL-3B-Instruct-GPTQ-Int4}"
} > "$MCOT_RESULTS_DIR/run-info.txt"
printf 'Kết quả validation %s\n' "$MCOT_RESULTS_DIR"

categories=(dress shirt toptee)
ready=()
failed=0
status="$MCOT_RESULTS_DIR/status.tsv"
printf 'category\tcheck_only\tvalidation\tlog\n' > "$status"
for category in "${categories[@]}"; do
    log="$MCOT_RESULTS_DIR/$category.check.log"
    if bash server/run.sh validate "$category" --batch-size 4 --check-only > "$log" 2>&1; then
        ready+=("$category")
        printf '%s check-only: ok | %s\n' "$category" "$log"
    else
        printf '%s\tfailed\tskipped\t%s\n' "$category" "$log" >> "$status"
        printf '%s check-only: thất bại, chặn validation | %s\n' "$category" "$log"
        failed=1
    fi
done
(( ${#ready[@]} )) || exit 1

runtime="/tmp/mcot-runpod-$UID"
mkdir -m 700 -p -- "$runtime"
[[ -O $runtime && ! -L $runtime ]] || exit 1
exec 8>"$runtime/gpu.lock"
blocker=
if ! flock -n 8; then
    blocker='GPU đang được một bước MCoT khác sử dụng.'
elif ! gpu_jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); then
    blocker='Không đọc được tiến trình CUDA từ nvidia-smi.'
elif [[ -n $gpu_jobs ]]; then
    blocker='GPU có tiến trình CUDA đang chạy.'
elif [[ ! -x .venvs/backend/bin/python || ! -x .venvs/vllm/bin/python ]]; then
    blocker='Thiếu môi trường backend hoặc vLLM. Chạy server/setup.sh service.'
fi

for category in "${ready[@]}"; do
    log="$MCOT_RESULTS_DIR/$category.validation.log"
    if [[ -n $blocker ]]; then
        printf '%s\n' "$blocker" > "$log"
        result=blocked
    elif bash server/run.sh validate "$category" --batch-size 4 > "$log" 2>&1; then
        result=ok
    else
        result=failed
    fi
    printf '%s\tok\t%s\t%s\n' "$category" "$result" "$log" >> "$status"
    printf '%s validation: %s | %s\n' "$category" "$result" "$log"
    if [[ $result != ok ]]; then failed=1; fi
done

find "$MCOT_RESULTS_DIR" -type f \( -name 'fashioniq_recall.csv' -o -name '*.json' \) -print
exit "$failed"
