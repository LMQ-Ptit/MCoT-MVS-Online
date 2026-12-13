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

mkdir -p -- "$MCOT_RESULTS_DIR"
MCOT_RESULTS_DIR=$(mktemp -d "$MCOT_RESULTS_DIR/section-5-$(date -u +%Y%m%d-%H%M%S)-XXXXXX")
log="$MCOT_RESULTS_DIR/benchmark.log"
printf 'Kết quả benchmark %s\nLog %s\n' "$MCOT_RESULTS_DIR" "$log"
{
    date -u --iso-8601=seconds
    git rev-parse HEAD
    git status --short
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
} > "$log"

runtime="/tmp/mcot-runpod-$UID"
mkdir -m 700 -p -- "$runtime"
[[ -O $runtime && ! -L $runtime ]] || exit 1
exec 8>"$runtime/gpu.lock"
if ! flock -n 8; then
    printf 'GPU đang được một bước MCoT khác sử dụng.\n' | tee -a "$log" >&2
    exit 1
fi
if [[ ! -x .venvs/backend/bin/python || ! -x .venvs/vllm/bin/python ]]; then
    printf 'Thiếu môi trường backend hoặc vLLM. Chạy server/setup.sh service.\n' | tee -a "$log" >&2
    exit 1
fi

exit_code=0
bash server/run.sh bench-pipeline >> "$log" 2>&1 || exit_code=$?
python3 - "$MCOT_RESULTS_DIR" "$exit_code" <<'PY'
import csv
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
code = int(sys.argv[2])
runs = sorted(root.glob("pipeline-batch-*"))
if not runs:
    print(f"Benchmark dừng trước khi đo. Mã thoát {code}. Log {root / 'benchmark.log'}")
    sys.exit(1)
run = runs[0]

def rows(name):
    path = run / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

qwen = rows("table_4_6_qwen_vram.csv")
if qwen:
    result = qwen[0]
    print(f"Qwen riêng: {result['status']} | VRAM hợp lệ {result['successful_vram_trials']}/5 | "
          f"{result.get('details', '')}")
else:
    print("Qwen riêng: thiếu phép đo")
pipeline = {row["batch_size_requested"]: row for row in rows("pipeline_batch_summary.csv")}
for size in ("1", "2", "4", "6", "8"):
    result = pipeline.get(size)
    if result is None:
        print(f"Pipeline batch {size}: thiếu phép đo")
    else:
        print(f"Pipeline batch {size}: {result['status']} | hợp lệ {result['successful_trials']}/20 | "
              f"{result.get('details', '')}")
report = run / "validation_report.json"
try:
    verified = json.loads(report.read_text(encoding="utf-8"))
    print(f"validation_report.json: {verified['status']} | {report}")
    for error in verified.get("errors", []):
        print(error)
except (OSError, ValueError, KeyError) as error:
    print(f"Thiếu xác nhận benchmark: {error}")
    verified = {}
for path in sorted(run.rglob("*")):
    if "runtime-cache" not in path.parts and path.is_file() and path.suffix in {".csv", ".json", ".jsonl", ".log"}:
        print(path)
sys.exit(0 if code == 0 and verified.get("status") == "ok" else 1)
PY
