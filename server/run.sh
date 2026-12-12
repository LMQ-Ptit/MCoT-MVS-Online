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
    validate)
        for option in "$@"; do
            if [[ "$option" == --check-only || "$option" == --help || "$option" == -h ]]; then
                exec "$backend" -u server/validate.py "$@"
            fi
        done
        ;;
    serve|bench-pipeline) ;;
    *) echo "Usage: bash server/run.sh {serve|validate|bench-qwen|bench-pipeline}" >&2; exit 2 ;;
esac
# Reserve about 12 GiB for the 7B GPTQ engine across both card sizes.
total=$(nvidia-smi --id=0 --query-gpu=memory.total --format=csv,noheader,nounits)
export MCOT_VLLM_GPU_MEMORY_UTILIZATION="${MCOT_VLLM_GPU_MEMORY_UTILIZATION:-$(awk -v mib="$total" 'BEGIN {printf "%.4f",12288/mib}')}"
export MCOT_BATCH_SIZE="${MCOT_BATCH_SIZE:-2}"
if ! [[ $MCOT_BATCH_SIZE =~ ^([1-9]|1[0-6])$ ]]; then
    echo "MCOT_BATCH_SIZE must be an integer from 1 to 16." >&2
    exit 2
fi
if [[ "$task" == bench-pipeline ]]; then exec "$backend" -u server/benchmark_pipeline.py; fi
weights="$MCOT_DATA_DIR/mcot-mvs-weights-full"
export MCOT_SAM_CHECKPOINT="${MCOT_SAM_CHECKPOINT:-$weights/sam2.1_hiera_large.pt}"
export MCOT_RAM_CHECKPOINT="${MCOT_RAM_CHECKPOINT:-$weights/ram_plus_swin_large_14m.pth}"
artifacts=("$MCOT_SAM_CHECKPOINT" "$MCOT_RAM_CHECKPOINT")
ports=(8001)
if [[ "$task" == serve ]]; then
    : "${MCOT_SEARCH_API_KEY:?Export MCOT_SEARCH_API_KEY}" "${MCOT_SEARCH_JWT_SECRET:?Export MCOT_SEARCH_JWT_SECRET}"
    case "${MCOT_CATEGORY:-dress}" in
        dress) gallery="$MCOT_DATA_DIR/mcot-vectors/gallery_dress_vectors.pt"; checkpoint=dress ;;
        toptee) gallery="$MCOT_DATA_DIR/mcot-vectors-toptee/gallery_toptee_vectors.pt"; checkpoint=toptee ;;
        *) echo "MCOT_CATEGORY must be dress or toptee." >&2; exit 2 ;;
    esac
    export MCOT_CIR_CHECKPOINT="${MCOT_CIR_CHECKPOINT:-$weights/$checkpoint.pt}"
    export MCOT_GALLERY_PATH="${MCOT_GALLERY_PATH:-$gallery}"
    artifacts+=("$MCOT_CIR_CHECKPOINT" "$MCOT_GALLERY_PATH")
    ports+=(8000)
fi
for path in "${artifacts[@]}"; do
    [[ -s "$path" ]] || { echo "Missing artifact: $path" >&2; exit 1; }
done
"$backend" - "${ports[@]}" <<'PY'
import socket
import sys
for port in map(int, sys.argv[1:]):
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
if [[ "$task" == validate ]]; then
    export MCOT_VLLM_BASE_URL="http://127.0.0.1:8001/v1"
    export MCOT_VLLM_API_KEY="EMPTY"
    "$backend" -u server/validate.py "$@"
    exit
fi
setsid "$backend" -m uvicorn app:app --app-dir server --workers 1 --host "${MCOT_BIND_HOST:-127.0.0.1}" --port 8000 &
children+=("$!")
wait -n "${children[@]}"
