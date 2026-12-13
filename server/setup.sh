#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONPATH=""
make_env() {
    local python_version="${2:-3.10}"
    local interpreter="python$python_version"
    local env_dir="$PWD/.venvs/$1"
    if [[ "$1" == qwen-bench && -n ${MCOT_QWEN_ENV_DIR:-} ]]; then
        env_dir="$MCOT_QWEN_ENV_DIR"
    fi
    py="$env_dir/bin/python"
    if [[ ! -x "$py" ]]; then
        if command -v "$interpreter" >/dev/null && "$interpreter" -c 'import ensurepip' >/dev/null 2>&1; then
            "$interpreter" -m venv "$env_dir"
        elif command -v uv >/dev/null; then
            uv venv --python "$python_version" --seed "$env_dir"
        else
            echo "Install Python $python_version with venv support, or install uv to provision it." >&2
            exit 1
        fi
    fi
    "$py" -m pip install "pip==24.3.1" "setuptools<81" wheel
}
case "${1:-service}" in
data)
    shift
    for option in "$@"; do
        if [[ "$option" == --check || "$option" == --help || "$option" == -h ]]; then
            exec python3 server/setup_data.py "$@"
        fi
    done
    data_python="$PWD/.venvs/data-kagglehub/bin/python"
    if [[ ! -x "$data_python" ]] || ! "$data_python" -c 'import kagglehub' >/dev/null 2>&1; then
        make_env data-kagglehub 3.11
        "$data_python" -m pip install kagglehub==1.0.3
    fi
    exec "$data_python" -u server/setup_data.py "$@"
    ;;
service)
    make_env backend
    "$py" -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
    "$py" -m pip install -r requirements.txt "numpy<2" transformers==4.49.0 timm==0.9.16 fairscale==0.4.13 \
        pycocotools sentencepiece "fastapi==0.115.14" uvicorn pyjwt python-multipart openai==1.93.0 \
        nvidia-ml-py "git+https://github.com/xinyu1205/recognize-anything.git"
    "$py" -m pip check
    PYTHONPATH="$PWD/segment:$PWD/src" "$py" -c 'import get_masks, model, jwt, openai, torch; print(torch.ones(1, device="cuda"))'
    make_env vllm
    index=https://download.pytorch.org/whl/cu126
    "$py" -m pip install --only-binary=:all: --no-deps --index-url "$index" xformers==0.0.30
    "$py" -m pip install --extra-index-url "$index" \
        'https://github.com/vllm-project/vllm/releases/download/v0.9.2/vllm-0.9.2%2Bcu126-cp38-abi3-manylinux1_x86_64.whl#sha256=d47bda5d71e03d975db5e0939fdb639dc8b9cd3e458ad4ab1f72b65ef630140d' \
        torch==2.7.0+cu126 torchvision==0.22.0+cu126 torchaudio==2.7.0+cu126 transformers==4.53.3 'fastapi[standard]==0.115.14'
    ;;
qwen-bench)
    make_env qwen-bench
    "$py" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
        'https://github.com/vllm-project/vllm/releases/download/v0.10.2/vllm-0.10.2-cp38-abi3-manylinux1_x86_64.whl#sha256=e0cba6110483d9bf25c4402d8655cf78d366dd13e4155210980cc3480ed98b7b' \
        torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 \
        xformers==0.0.32.post1 transformers==4.55.2 bitsandbytes==0.46.1 nvidia-ml-py
    ;;
*) echo "Usage: bash server/setup.sh {service|qwen-bench|data [--check]}" >&2; exit 2 ;;
esac
"$py" -m pip check
"$py" -c 'import vllm, torch; print(vllm.__version__, torch.__version__, torch.ones(1, device="cuda"))'
