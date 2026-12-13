#!/usr/bin/env bash
set -euo pipefail
umask 077

cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/.."
export MCOT_DATA_DIR="${MCOT_DATA_DIR:-/workspace/mcot-data}"
export MCOT_RESULTS_DIR="${MCOT_RESULTS_DIR:-/workspace/mcot-results}"
export HF_HOME="${HF_HOME:-${MCOT_HF_HOME:-/workspace/huggingface}}"
export XDG_CACHE_HOME="${MCOT_XDG_CACHE_HOME:-/workspace/mcot-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/workspace/uv-python}"
export PYTHONPATH="" PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0

runtime="/tmp/mcot-runpod-$UID"
mkdir -m 700 -p -- "$runtime"
[[ -O $runtime && ! -L $runtime ]] || exit 1
exec 8>"$runtime/gpu.lock"
if ! flock -n 8; then
    printf 'GPU đang được một tác vụ MCoT sử dụng. Dừng service bằng bash server/run_section_3.sh stop trước khi đo.\n' >&2
    exit 1
fi

nvidia-smi -i 0 --query-gpu=name,memory.total,driver_version --format=csv
gpu_jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "${gpu_jobs//[[:space:]]/}" ]]; then
    printf 'GPU 0 đang có tiến trình CUDA. Dừng các tác vụ đang chạy trước khi đo.\n' >&2
    exit 1
fi

if [[ -z "${MCOT_QUERY_FILE:-}" ]] && ! bash server/setup.sh data --check --images-only; then
    bash server/setup.sh data --images-only
fi

python="${MCOT_QWEN_ENV_DIR:-.venvs/qwen-bench}/bin/python"
if [[ ! -x $python ]] || ! "$python" -c '
from importlib.metadata import version
assert version("vllm").split("+")[0] == "0.10.2"
assert version("bitsandbytes") == "0.46.1"
version("nvidia-ml-py")
import pynvml
'; then
    bash server/setup.sh qwen-bench
fi
"$python" -c 'import torch; assert torch.cuda.device_count() == 1; torch.empty(1, device="cuda")'

mkdir -p -- "$MCOT_RESULTS_DIR"
MCOT_RESULTS_DIR=$(mktemp -d "$MCOT_RESULTS_DIR/qwen-tables-$(date -u +%Y%m%d-%H%M%S)-XXXXXX")
printf 'Thư mục kết quả và log %s\n' "$MCOT_RESULTS_DIR"
bash server/run.sh bench-qwen 2>&1 | tee "$MCOT_RESULTS_DIR/benchmark.log"
