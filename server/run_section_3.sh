#!/usr/bin/env bash
set +x
set -euo pipefail
umask 077

cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/.."
repo=$PWD
runtime="/tmp/mcot-runpod-$UID"
mkdir -m 700 -p -- "$runtime"
[[ -O $runtime && ! -L $runtime ]] || exit 1
exec 9>"$runtime/section-3.lock"
flock -x 9

process_start() {
    local stat
    local -a fields
    [[ $1 =~ ^[1-9][0-9]*$ ]] || return 1
    stat=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
    read -ra fields <<< "${stat##*) }"
    [[ ${fields[0]} != Z ]] || return 1
    printf '%s\n' "${fields[19]}"
}

managed() {
    local saved_start current_start
    read -r pid saved_start log 2>/dev/null < "$runtime/$1.pid" || return 1
    current_start=$(process_start "$pid") && [[ $current_start == "$saved_start" ]]
}

stop_managed() {
    local name=$1
    if managed "$name"; then
        kill -TERM "$pid" 2>/dev/null || true
        for ((i=0; i<30; i++)); do
            managed "$name" || break
            sleep 1
        done
        if managed "$name"; then
            printf '%s PID %s: chưa dừng. Log %s\n' "$name" "$pid" "$log" >&2
            return 1
        fi
    fi
    rm -f -- "$runtime/$name.pid"
    printf '%s: đã dừng\n' "$name"
}

case "${1:-start}" in
    stop)
        status=0
        stop_managed ngrok || status=1
        stop_managed service || status=1
        rm -f -- "$runtime/https-verified"
        exit "$status"
        ;;
    status)
        for name in service ngrok; do
            if managed "$name"; then
                printf '%s PID %s | %s\n' "$name" "$pid" "$log"
                if [[ $name == ngrok && -r $runtime/https-verified ]]; then
                    read -r verified_pid url < "$runtime/https-verified"
                    [[ $verified_pid != "$pid" ]] || printf '%s\n' "$url"
                fi
            else
                printf '%s: đã dừng\n' "$name"
            fi
        done
        exit 0
        ;;
    start) ;;
    *) printf 'Cách dùng: %s {start|stop|status}\n' "$0" >&2; exit 2 ;;
esac

config=${MCOT_ENV_FILE:-/workspace/.mcot-env}
if [[ -e $config || -n ${MCOT_ENV_FILE:-} ]]; then
    config=$(realpath -e -- "$config")
    case "$config" in
        "$repo"|"$repo"/*) printf 'MCOT_ENV_FILE phải nằm ngoài repo.\n' >&2; exit 2 ;;
    esac
    set -a
    source "$config"
    set +a
fi

export PATH="/workspace/.local/bin:$PATH"
export MCOT_DATA_DIR="${MCOT_DATA_DIR:-/workspace/mcot-data}"
export MCOT_RESULTS_DIR="${MCOT_RESULTS_DIR:-/workspace/mcot-results}"
export HF_HOME="${MCOT_HF_HOME:-/workspace/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export XDG_CACHE_HOME="${MCOT_XDG_CACHE_HOME:-/workspace/mcot-cache}"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export MCOT_CATEGORY="${MCOT_CATEGORY:-toptee}" MCOT_BIND_HOST=127.0.0.1 MCOT_BENCHMARK=0
unset MCOT_VLLM_BASE_URL
export MCOT_VLLM_API_KEY=EMPTY
export NGROK_AUTHTOKEN
unset MCOT_CIR_CHECKPOINT MCOT_GALLERY_PATH

mkdir -p -- "$MCOT_RESULTS_DIR"
run_dir=$(mktemp -d "$MCOT_RESULTS_DIR/section-3-$(date -u +%Y%m%d-%H%M%S)-XXXXXX")
checks="$run_dir/checks.log"
check() { printf '%s\n' "$*" >> "$checks"; }
printf 'Log kiểm tra %s\n' "$checks"

missing=()
[[ -n ${NGROK_DOMAIN:-} ]] || missing+=(NGROK_DOMAIN)
[[ -n ${NGROK_AUTHTOKEN:-} ]] || missing+=(NGROK_AUTHTOKEN)
if (( ${#missing[@]} )); then
    check "ngrok / HTTPS: chờ cấu hình ${missing[*]}."
    printf 'HTTPS chờ cấu hình %s\n' "${missing[*]}"
fi


bash server/setup.sh data --check >> "$checks" 2>&1 || {
    check "Nội bộ token/API đơn/API batch: chặn bởi dữ liệu."
    printf 'Kiểm tra dữ liệu thất bại.\n' >&2
    exit 1
}
for env in backend vllm; do
    [[ -x .venvs/$env/bin/python ]] || { check "Thiếu .venvs/$env. Chạy server/setup.sh service."; exit 1; }
done

if [[ -z ${MCOT_SEARCH_API_KEY:-} || -z ${MCOT_SEARCH_JWT_SECRET:-} ]]; then
    keys=/workspace/.mcot-keys
    if [[ ! -e $keys ]]; then
        key_tmp=$(mktemp /workspace/.mcot-keys.XXXXXX)
        printf 'export MCOT_SEARCH_API_KEY=%s\nexport MCOT_SEARCH_JWT_SECRET=%s\n' \
            "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" > "$key_tmp"
        if ! ln -- "$key_tmp" "$keys" 2>/dev/null && [[ ! -f $keys ]]; then
            rm -f -- "$key_tmp"
            check "Không thể lưu MCOT_SEARCH_API_KEY và MCOT_SEARCH_JWT_SECRET tại $keys."
            exit 1
        fi
        rm -f -- "$key_tmp"
    fi
    supplied_key=${MCOT_SEARCH_API_KEY:-}
    supplied_secret=${MCOT_SEARCH_JWT_SECRET:-}
    source "$keys"
    export MCOT_SEARCH_API_KEY="${supplied_key:-${MCOT_SEARCH_API_KEY:?}}"
    export MCOT_SEARCH_JWT_SECRET="${supplied_secret:-${MCOT_SEARCH_JWT_SECRET:?}}"
fi
export MCOT_SEARCH_API_KEY MCOT_SEARCH_JWT_SECRET

launch() {
    local name=$1 output=$2 child start_time
    shift 2
    nohup setsid "$@" >> "$output" 2>&1 < /dev/null 9>&- &
    child=$!
    start_time=$(process_start "$child") || { check "$name: tiến trình đã thoát. $output"; return 1; }
    printf '%s %s %s\n' "$child" "$start_time" "$output" > "$runtime/$name.pid"
}

local_url=http://127.0.0.1:8000
wait_local() {
    local deadline=$((SECONDS + ${MCOT_SERVICE_READY_TIMEOUT:-2400}))
    while managed service && (( SECONDS < deadline )); do
        # run.sh starts this FastAPI instance only after vLLM responds on port 8001.
        if grep -Fq 'Application startup complete.' "$log" &&
           curl -qfsS --noproxy '*' --max-time 3 "$local_url/openapi.json" 2>/dev/null |
            python3 -c 'import json, sys
try:
    ready = json.load(sys.stdin).get("info", {}).get("title") == "MCoT Search API"
except ValueError:
    ready = False
sys.exit(0 if ready else 1)'; then
            check "Qwen 8001: ok"
            check "FastAPI 8000: ok"
            return 0
        fi
        sleep 2
    done
    check "Qwen/FastAPI: tiến trình đã thoát hoặc hết thời gian chờ."
    check "Nội bộ token/API đơn/API batch: chờ FastAPI."
    return 1
}

smoke() {
    .venvs/backend/bin/python - "$1" "$2" >> "$checks" 2>&1 <<'PY'
import json
import os
from pathlib import Path
import sys

import requests

label, base = sys.argv[1:]
images = Path(os.environ["MCOT_DATA_DIR"]) / "fashion-iq-images"
category = os.environ["MCOT_CATEGORY"]
captions = Path("data/fiq/fashionIQ_dataset/captions") / f"cap.{category}.val.json"
probes = [
    (f"{row['candidate']}.png", ". ".join(text.strip().rstrip(".") for text in row["captions"]) + ".")
    for row in json.loads(captions.read_text(encoding="utf-8"))[:2]
]
session = requests.Session()
session.trust_env = False
session.headers["ngrok-skip-browser-warning"] = "true"

def post(stage, path, **kwargs):
    try:
        response = session.post(base + path, timeout=(10, 180), allow_redirects=False, **kwargs)
        if response.status_code != 200:
            print(f"{label} {stage}: HTTP {response.status_code}")
            return None
        return response.json()
    except (requests.RequestException, ValueError, OSError) as error:
        print(f"{label} {stage}: {type(error).__name__}")
        return None

def valid(row, text):
    return (isinstance(row, dict) and row.get("query_text") == text
            and isinstance(row.get("results"), list) and len(row["results"]) == 5
            and all(isinstance(hit, dict) and hit.get("image_id") for hit in row["results"]))

token = post("token", "/api/token", headers={"X-API-KEY": os.environ["MCOT_SEARCH_API_KEY"]})
if not isinstance(token, dict) or not token.get("access_token"):
    print(f"{label} token: thất bại")
    print(f"{label} API đơn và batch: chờ token hợp lệ")
    sys.exit(1)
print(f"{label} token: ok")
session.headers["Authorization"] = "Bearer " + token["access_token"]
try:
    files = [(name, (images / name).read_bytes(), text) for name, text in probes]
except OSError:
    print(f"{label} API đơn và batch: thiếu ảnh kiểm thử FashionIQ")
    sys.exit(1)
name, content, text = files[0]
single = post("API đơn", "/api/list", data={"text": text, "top_k": 5},
              files={"image": (name, content, "image/png")})
single_ok = valid(single, text)
print(f"{label} API đơn: {'ok' if single_ok else 'thất bại'}")
batch = post("API batch", "/api/list/batch",
             data=[("texts", text) for _, _, text in files] + [("batch_size", 2), ("top_k", 5)],
             files=[("images", (name, content, "image/png")) for name, content, _ in files])
batch_ok = (isinstance(batch, dict) and batch.get("batch_size") == 2
            and isinstance(batch.get("results"), list) and len(batch["results"]) == 2
            and all(valid(row, probe[1]) for row, probe in zip(batch["results"], probes)))
print(f"{label} API batch: {'ok' if batch_ok else 'thất bại'}")
sys.exit(0 if single_ok and batch_ok else 1)
PY
}

if ! managed service; then
    stop_managed ngrok >/dev/null
    launch service "$run_dir/service.log" env -u NGROK_AUTHTOKEN bash -c '
        exec 8>"$1"
        flock -n 8 || { echo "GPU đang được một bước MCoT khác sử dụng."; exit 1; }
        exec bash server/run.sh serve
    ' bash "$runtime/gpu.lock"
fi
if managed service; then printf 'service PID %s | %s\n' "$pid" "$log"; fi
if ! wait_local; then
    stop_managed ngrok >/dev/null
    stop_managed service >/dev/null
    exit 1
fi
smoke_status=0
smoke nội-bộ "$local_url" || smoke_status=1

if (( ${#missing[@]} )); then exit "$smoke_status"; fi

domain=${NGROK_DOMAIN#https://}
domain=${domain%/}
if ! [[ $domain =~ ^([a-zA-Z0-9]([a-zA-Z0-9-]*[a-zA-Z0-9])?\.)+[a-zA-Z0-9]([a-zA-Z0-9-]*[a-zA-Z0-9])?$ ]]; then
    check "NGROK_DOMAIN phải là hostname hoặc HTTPS base URL."
    exit 2
fi
https_url="https://${domain,,}"
ngrok_bin=$(command -v ngrok) || {
    check "Thiếu ngrok CLI. Cài vào /workspace/.local/bin hoặc đặt trong PATH."
    exit 1
}
if managed ngrok && [[ $(cat "$runtime/ngrok-url" 2>/dev/null || true) != "$https_url" ]]; then
    stop_managed ngrok >/dev/null
fi
rm -f -- "$runtime/https-verified"
if ! managed ngrok; then
    # Use an isolated agent config and redact the token from agent diagnostics.
    printf 'version: 3\nagent:\n  web_addr: 127.0.0.1:4040\n' > "$run_dir/ngrok.yml"
    launch ngrok "$run_dir/ngrok.log" env -u MCOT_SEARCH_API_KEY -u MCOT_SEARCH_JWT_SECRET bash -c '
        exec "$@" > >(python3 -u -c "import os, sys
token = os.environ[\"NGROK_AUTHTOKEN\"]
for line in sys.stdin:
    print(line.replace(token, \"[REDACTED]\"), end=\"\")") 2>&1
    ' bash "$ngrok_bin" http 127.0.0.1:8000 --config "$run_dir/ngrok.yml" --url "$https_url" \
        --inspect=false --log=stdout --log-level=info
    printf '%s\n' "$https_url" > "$runtime/ngrok-url"
fi
if managed ngrok; then printf 'ngrok PID %s | %s\n' "$pid" "$log"; fi
deadline=$((SECONDS + ${MCOT_NGROK_READY_TIMEOUT:-90}))
while managed ngrok && (( SECONDS < deadline )); do
    if curl -qfsS --noproxy '*' --max-time 3 http://127.0.0.1:4040/api/tunnels 2>/dev/null |
        python3 -c 'import json, sys
try:
    ready = any(t.get("public_url") == sys.argv[1] and
                t.get("config", {}).get("addr", "").removeprefix("http://") == "127.0.0.1:8000"
                for t in json.load(sys.stdin)["tunnels"])
except (ValueError, KeyError):
    ready = False
sys.exit(0 if ready else 1)' "$https_url" &&
        curl -qfsS --max-time 8 -H 'ngrok-skip-browser-warning: true' "$https_url/openapi.json" >/dev/null 2>&1; then
        check "ngrok / HTTPS: sẵn sàng"
        if smoke HTTPS "$https_url"; then
            printf '%s %s\n' "$pid" "$https_url" > "$runtime/https-verified"
            printf '%s\n' "$https_url"
            exit "$smoke_status"
        fi
        exit 1
    fi
    sleep 2
done
check "ngrok / HTTPS: agent đã thoát hoặc hết thời gian chờ domain."
stop_managed ngrok >/dev/null
exit 1
