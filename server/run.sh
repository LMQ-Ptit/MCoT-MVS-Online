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
    bench-qwen) exec "${MCOT_QWEN_ENV_DIR:-.venvs/qwen-bench}/bin/python" -u server/benchmark_qwen.py ;;
    validate)
        for option in "$@"; do
            if [[ "$option" == --check-only || "$option" == --help || "$option" == -h ]]; then
                exec python3 -u server/validate.py "$@"
            fi
        done
        ;;
    serve|bench-pipeline) ;;
    *) echo "Usage: bash server/run.sh {serve|validate|bench-qwen|bench-pipeline}" >&2; exit 2 ;;
esac
# Keep the existing GPTQ VRAM budget across GPU sizes.
total=$(nvidia-smi --id=0 --query-gpu=memory.total --format=csv,noheader,nounits)
export MCOT_VLLM_GPU_MEMORY_UTILIZATION="${MCOT_VLLM_GPU_MEMORY_UTILIZATION:-$(awk -v mib="$total" 'BEGIN {printf "%.4f",12288/mib}')}"
export MCOT_BATCH_SIZE="${MCOT_BATCH_SIZE:-2}"
if ! [[ $MCOT_BATCH_SIZE =~ ^([1-9]|1[0-6])$ ]]; then
    echo "MCOT_BATCH_SIZE must be an integer from 1 to 16." >&2
    exit 2
fi
# A Pod template can already own 8001 on IPv4. IPv6 loopback can use the same port.
if [[ -z ${MCOT_VLLM_HOST:-} && -r /workspace/.mcot-vllm-host ]]; then
    read -r MCOT_VLLM_HOST < /workspace/.mcot-vllm-host
fi
export MCOT_VLLM_HOST="${MCOT_VLLM_HOST:-127.0.0.1}"
case "$MCOT_VLLM_HOST" in
    127.0.0.1) vllm_address=127.0.0.1 ;;
    ::1) vllm_address='[::1]' ;;
    *) echo "MCOT_VLLM_HOST must be 127.0.0.1 or ::1." >&2; exit 2 ;;
esac
export MCOT_VLLM_LOCAL_URL="http://$vllm_address:8001/v1"
proxy_exclusions=${no_proxy:-${NO_PROXY:-}}
export NO_PROXY="${proxy_exclusions:+$proxy_exclusions,}localhost,127.0.0.1,::1"
export no_proxy="$NO_PROXY"
export MCOT_CATEGORY="${MCOT_CATEGORY:-toptee}"
if [[ $task == serve || $task == bench-pipeline ]]; then
    case "$MCOT_CATEGORY" in
        dress) gallery="$MCOT_DATA_DIR/mcot-vectors/gallery_dress_vectors.pt" ;;
        toptee) gallery="$MCOT_DATA_DIR/mcot-vectors-toptee/gallery_toptee_vectors.runtime.pt" ;;
        *) echo "MCOT_CATEGORY must be dress or toptee." >&2; exit 2 ;;
    esac
    export MCOT_GALLERY_PATH="${MCOT_GALLERY_PATH:-$gallery}"
    if [[ $MCOT_CATEGORY == toptee && $MCOT_GALLERY_PATH == "$gallery" ]]; then
        source_gallery="$MCOT_DATA_DIR/mcot-vectors-toptee/gallery_toptee_vectors.pt"
        [[ -s $source_gallery ]] || { echo "Missing Kaggle gallery: $source_gallery. Run server/setup.sh data." >&2; exit 1; }
        if [[ ! -s $gallery || $source_gallery -nt $gallery ]]; then
            .venvs/vllm/bin/python -u server/prepare_toptee_gallery.py "$source_gallery" "$gallery"
        fi
    fi
fi
if [[ "$task" == bench-pipeline ]]; then exec "$backend" -u server/benchmark_pipeline.py; fi
weights="$MCOT_DATA_DIR/mcot-mvs-weights-full"
export MCOT_SAM_CHECKPOINT="${MCOT_SAM_CHECKPOINT:-$weights/sam2.1_hiera_large.pt}"
export MCOT_RAM_CHECKPOINT="${MCOT_RAM_CHECKPOINT:-$weights/ram_plus_swin_large_14m.pth}"
artifacts=("$MCOT_SAM_CHECKPOINT" "$MCOT_RAM_CHECKPOINT")
endpoints=("$MCOT_VLLM_HOST" 8001)
if [[ "$task" == serve ]]; then
    : "${MCOT_SEARCH_API_KEY:?Export MCOT_SEARCH_API_KEY}" "${MCOT_SEARCH_JWT_SECRET:?Export MCOT_SEARCH_JWT_SECRET}"
    export MCOT_CIR_CHECKPOINT="${MCOT_CIR_CHECKPOINT:-$weights/$MCOT_CATEGORY.pt}"
    artifacts+=("$MCOT_CIR_CHECKPOINT" "$MCOT_GALLERY_PATH")
    endpoints+=("${MCOT_BIND_HOST:-127.0.0.1}" 8000)
fi
for path in "${artifacts[@]}"; do
    [[ -s "$path" ]] || { echo "Missing artifact: $path" >&2; exit 1; }
done
"$backend" - "${endpoints[@]}" <<'PY'
import socket
import sys
for host, port in zip(sys.argv[1::2], sys.argv[2::2]):
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, int(port)))
        except OSError as error:
            raise SystemExit(f"Cannot bind {host} port {port}: {error}") from error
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
until curl -qfsS --noproxy '*' --max-time 3 "$MCOT_VLLM_LOCAL_URL/models" >/dev/null 2>&1; do
    kill -0 "${children[0]}" || { echo "vLLM exited; see log above" >&2; exit 1; }
    (( SECONDS < deadline )) || { echo "vLLM startup deadline exceeded" >&2; exit 1; }
    sleep 2
done
if [[ "$task" == validate ]]; then
    export MCOT_VLLM_BASE_URL="$MCOT_VLLM_LOCAL_URL"
    export MCOT_VLLM_API_KEY="EMPTY"
    setsid "$backend" -u server/validate.py "$@" &
    children+=("$!")
    wait "${children[1]}"
    exit
fi
export MCOT_VLLM_BASE_URL="${MCOT_VLLM_BASE_URL:-$MCOT_VLLM_LOCAL_URL}"
setsid "$backend" -m uvicorn app:app --app-dir server --workers 1 --host "${MCOT_BIND_HOST:-127.0.0.1}" --port 8000 &
children+=("$!")
wait -n "${children[@]}"
