#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/.."
if [[ ${1:-} == --scores && $# == 3 ]]; then
    exec python3 "$repo_dir/server/qwen_thesis_report.py" "$2" "$3"
fi
if (( $# )); then
    printf 'Usage: %s [--scores RUN_DIR SCORES_JSON]\n' "$0" >&2
    exit 2
fi

export MCOT_QWEN_VRAM_REPEATS="${MCOT_QWEN_VRAM_REPEATS:-3}"
if ! [[ $MCOT_QWEN_VRAM_REPEATS =~ ^[1-5]$ ]]; then
    printf 'MCOT_QWEN_VRAM_REPEATS must be between 1 and 5.\n' >&2
    exit 2
fi
exec bash "$repo_dir/server/run_qwen_tables.sh"
