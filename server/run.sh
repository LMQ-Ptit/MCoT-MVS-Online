#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="" PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export MCOT_DATA_DIR="${MCOT_DATA_DIR:-$HOME/mcot-data}" MCOT_RESULTS_DIR="${MCOT_RESULTS_DIR:-$HOME/mcot-results}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$MCOT_RESULTS_DIR"
backend="$PWD/.venvs/backend/bin/python"
task="${1:-serve}"
if [[ $# -gt 0 ]]; then shift; fi
case "$task" in
    bench-qwen) exec .venvs/qwen-bench/bin/python -u server/benchmark_qwen.py ;;
    validate) exec "$backend" -u server/validate.py "$@" ;;
    serve|bench-pipeline) ;;
    *) echo "Usage: bash server/run.sh {serve|validate|bench-qwen|bench-pipeline}" >&2; exit 2 ;;
esac
# Reserve about 8 GiB for the GPTQ engine across both card sizes.
total=$(nvidia-smi --id=0 --query-gpu=memory.total --format=csv,noheader,nounits)
export MCOT_VLLM_GPU_MEMORY_UTILIZATION="${MCOT_VLLM_GPU_MEMORY_UTILIZATION:-$(awk -v mib="$total" 'BEGIN {printf "%.4f",8192/mib}')}"
export MCOT_BATCH_SIZE="${MCOT_BATCH_SIZE:-2}"
if ! [[ $MCOT_BATCH_SIZE =~ ^([1-9]|1[0-6])$ ]]; then
    echo "MCOT_BATCH_SIZE must be an integer from 1 to 16." >&2
    exit 2
fi
if [[ "$task" == bench-pipeline ]]; then exec "$backend" -u server/benchmark_pipeline.py; fi
: "${MCOT_SEARCH_API_KEY:?Export MCOT_SEARCH_API_KEY}" "${MCOT_SEARCH_JWT_SECRET:?Export MCOT_SEARCH_JWT_SECRET}"
weights="$MCOT_DATA_DIR/mcot-mvs-weights-full"
case "${MCOT_CATEGORY:-toptee}" in
    dress) gallery="$MCOT_DATA_DIR/mcot-vectors/gallery_dress_vectors.pt"; checkpoint=dress ;;
    toptee) gallery="$MCOT_DATA_DIR/mcot-vectors-toptee/gallery_toptee_vectors.pt"; checkpoint=toptee ;;
    *) echo "MCOT_CATEGORY must be dress or toptee." >&2; exit 2 ;;
esac
export MCOT_CIR_CHECKPOINT="${MCOT_CIR_CHECKPOINT:-$weights/$checkpoint.pt}"
export MCOT_SAM_CHECKPOINT="${MCOT_SAM_CHECKPOINT:-$weights/sam2.1_hiera_large.pt}"
export MCOT_RAM_CHECKPOINT="${MCOT_RAM_CHECKPOINT:-$weights/ram_plus_swin_large_14m.pth}"
export MCOT_GALLERY_PATH="${MCOT_GALLERY_PATH:-$gallery}"
for path in "$MCOT_CIR_CHECKPOINT" "$MCOT_SAM_CHECKPOINT" "$MCOT_RAM_CHECKPOINT" "$MCOT_GALLERY_PATH"; do
    [[ -s "$path" ]] || { echo "Missing artifact: $path" >&2; exit 1; }
done
"$backend" - <<'PY'
import socket
for port in (8000, 8001):
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))
PY
children=()
cleanup() {
    for pid in "${children[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    for ((i=0; i<15; i++)); do
        local alive=0
        for pid in "${children[@]}"; do
            if kill -0 -- "-$pid" 2>/dev/null; then alive=1; fi
        done
        (( alive )) || break
        sleep 1
    done
    for pid in "${children[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
setsid bash server/vllm.sh & children+=("$!")
deadline=$((SECONDS + ${MCOT_STARTUP_TIMEOUT:-1200}))
until curl -fsS --max-time 3 http://127.0.0.1:8001/v1/models >/dev/null 2>&1; do
    kill -0 "${children[0]}" || { echo "vLLM exited; see log above" >&2; exit 1; }
    (( SECONDS < deadline )) || { echo "vLLM startup deadline exceeded" >&2; exit 1; }
    sleep 2
done
setsid "$backend" -m uvicorn app:app --app-dir server --workers 1 --host "${MCOT_BIND_HOST:-127.0.0.1}" --port 8000 &
children+=("$!")
wait -n "${children[@]}"
