import os
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from math import ceil
from pathlib import Path

WORK_DIR = Path(os.environ["MCOT_RESULTS_DIR"])
RUN_DIR = WORK_DIR / ("qwen-benchmark-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
RUN_DIR.mkdir(parents=True)

IMAGES_DIR = Path(os.environ["MCOT_DATA_DIR"]) / "fashion-iq-images"
DATA_PATH = os.environ.get("MCOT_QUERY_FILE")
WARMUP_RUNS = 1
REPEATS = 5
VRAM_REPEATS = int(os.environ.get("MCOT_QWEN_VRAM_REPEATS", "0"))
MAX_NEW_TOKENS = 256
MAX_MODEL_LEN = 2048
KV_CACHE_BLOCK_SIZE = 16
KV_CACHE_BLOCKS = 160
GPU_MEMORY_UTILIZATION = 0.90
CASE_TIMEOUT_MINUTES = 40
SELECT_CASES = tuple(filter(None, os.environ.get("MCOT_CASES", "").split(",")))  # Rỗng chạy cả 8. Có thể chọn ("3b-awq", "7b-awq", "3b-nf4", "7b-nf4").

cases = {
    "3b-fp16": ("Qwen/Qwen2.5-VL-3B-Instruct", "vllm", None, 1),
    "3b-nf4": ("Qwen/Qwen2.5-VL-3B-Instruct", "vllm", "nf4", 1),
    "3b-awq": ("Qwen/Qwen2.5-VL-3B-Instruct-AWQ", "vllm", "awq", 1),
    "3b-gptq": ("hfl/Qwen2.5-VL-3B-Instruct-GPTQ-Int4", "vllm", "gptq", 1),
    "7b-fp16": ("Qwen/Qwen2.5-VL-7B-Instruct", "vllm", None, 1),
    "7b-nf4": ("Qwen/Qwen2.5-VL-7B-Instruct", "vllm", "nf4", 1),
    "7b-awq": ("Qwen/Qwen2.5-VL-7B-Instruct-AWQ", "vllm", "awq", 1),
    "7b-gptq": ("hfl/Qwen2.5-VL-7B-Instruct-GPTQ-Int4", "vllm", "gptq", 1),
}
gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version", "--format=csv,noheader"], text=True
).strip()
gpus_by_index = {}
for line in gpu_info.splitlines():
    index, uuid, name, memory, driver = map(str.strip, line.split(","))
    gpus_by_index[index] = {"uuid": uuid, "name": name, "memory_total": memory, "driver_version": driver}
gpu_ids = list(gpus_by_index)
visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
if visible_devices is not None:
    gpu_ids = [gpu for gpu in visible_devices.split(",") if gpu in gpu_ids]
if not gpu_ids:
    raise RuntimeError("Cần một GPU NVIDIA hiển thị trong nvidia-smi.")
if (set(SELECT_CASES) - cases.keys()
        or WARMUP_RUNS < 1 or REPEATS < 1 or not 0 <= VRAM_REPEATS <= 5 or not 1 <= MAX_NEW_TOKENS <= 512
        or CASE_TIMEOUT_MINUTES < 1):
    raise ValueError("Kiểm tra các cấu hình chọn model, GPU, warm-up, số lượt đo và giới hạn token.")
if KV_CACHE_BLOCK_SIZE not in (8, 16, 32) or KV_CACHE_BLOCKS * KV_CACHE_BLOCK_SIZE < MAX_MODEL_LEN:
    raise ValueError("Dung lượng KV cache cố định phải đủ cho max_model_len.")
print(gpu_info)
print(f"KV cache cố định: {KV_CACHE_BLOCKS} block × {KV_CACHE_BLOCK_SIZE} token")
print("Thư mục kết quả:", RUN_DIR)

import hashlib
import json
import re

from PIL import Image, ImageOps



prepared_manifest = RUN_DIR / "prepared_queries.json"
prepared_manifest.unlink(missing_ok=True)
data_path = Path(DATA_PATH) if DATA_PATH else Path(__file__).resolve().parents[1] / "configs/fashioniq_qwen_queries.json"
benchmark_data = json.loads(data_path.read_text(encoding="utf-8-sig"))
queries = benchmark_data["queries"]
if not queries:
    raise ValueError("data.json chưa có truy vấn.")
query_ids = set()
missing = []
for item in queries:
    query_id = item["query_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", query_id) or query_id in query_ids:
        raise ValueError(f"ID truy vấn không hợp lệ hoặc bị trùng: {query_id}")
    query_ids.add(query_id)
    if not item["query_text"].strip():
        raise ValueError(f"Thiếu mô tả chỉnh sửa cho {query_id}.")
    for field in ("candidate", "target"):
        image_id = item[field]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", image_id):
            raise ValueError(f"ID ảnh không hợp lệ: {image_id}")
        image_path = IMAGES_DIR / f"{image_id}.png"
        if not image_path.is_file():
            missing.append(str(image_path))
if missing:
    raise FileNotFoundError("Thiếu ảnh FashionIQ:\n" + "\n".join(sorted(set(missing))))

prepared_dir = RUN_DIR / "prepared_images"
prepared_dir.mkdir(exist_ok=True)
benchmark_queries = []
for item in queries:
    filename = f'{item["candidate"]}.png'
    prepared = prepared_dir / filename
    with Image.open(IMAGES_DIR / filename) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    image.save(prepared)
    benchmark_queries.append({
        **item, "candidate_image": filename, "target_image": f'{item["target"]}.png',
        "prepared_image": str(prepared.relative_to(RUN_DIR)), "prepared_size": list(image.size),
        "image_sha256": hashlib.sha256(prepared.read_bytes()).hexdigest(),
    })

(RUN_DIR / "data.json").write_text(json.dumps(benchmark_data, ensure_ascii=False, indent=2), encoding="utf-8")
manifest_tmp = prepared_manifest.with_suffix(".tmp")
manifest_tmp.write_text(json.dumps({
    "dataset": benchmark_data["dataset"],
    "split": benchmark_data["split"],
    "queries": benchmark_queries,
}, ensure_ascii=False, indent=2), encoding="utf-8")
manifest_tmp.replace(prepared_manifest)
print(f"Số truy vấn dùng chung cho các cấu hình: {len(benchmark_queries)}")

import csv
import json
import signal
from contextlib import contextmanager, suppress
from statistics import mean, median

from threading import Event, Thread


WORKER = Path(__file__).with_name("qwen_worker.py")
SUMMARY = RUN_DIR / "qwen_inference_summary.csv"
TRIALS = RUN_DIR / "qwen_inference_trials.csv"
RESULTS = RUN_DIR / "qwen_benchmark_results.json"
TABLE_LATENCY = RUN_DIR / "table_4_9_qwen_latency.csv"
TABLE_VRAM = RUN_DIR / "table_4_10_qwen_vram.csv"
case_columns = ["case", "model_id", "model_revision", "runtime", "quantization", "gpus", "gpu_name", "awq_kernel"]
latency_columns = [
    *case_columns, "status", "query_count", "successful_trials", "snapshot_seconds", "load_seconds",
    "median_seconds", "mean_seconds", "min_seconds", "max_seconds", "p95_seconds",
    "median_output_tokens", "median_tokens_per_second", "hit_output_limit_count", "details",
]
vram_columns = [
    *case_columns, "status", "infer_vram_query_id", "infer_vram_ready_mib", "infer_vram_peak_mib",
    "infer_vram_peak_by_gpu_mib", "infer_vram_extra_mib", "infer_vram_samples", "infer_vram_output_tokens",
    "model_weights_mib", "kv_cache_total_mib", "kv_cache_blocks_actual", "details",
]
summary_columns = [
    *latency_columns,
    "vram_baseline_mib", "vram_peak_mib", "vram_increase_mib", "vram_peak_by_gpu_mib", "vram_samples",
    "model_weights_mib", "kv_cache_total_mib", "kv_cache_blocks_actual", "vllm_memory_by_rank", "vllm_memory_error",
    "infer_vram_ready_mib", "infer_vram_peak_mib", "infer_vram_extra_mib", "infer_vram_peak_by_gpu_mib",
    "infer_vram_samples", "infer_vram_output_tokens", "infer_vram_query_id", "infer_vram_error",
]
trial_columns = ["case", "query_id", "trial", "seconds", "input_tokens", "output_tokens", "finish_reason", "parse_status"]
selected_cases = [(case, spec) for case, spec in cases.items() if not SELECT_CASES or case in SELECT_CASES]
metadata = {
    "dataset": benchmark_data["dataset"],
    "split": benchmark_data["split"],
    "images_dir": str(IMAGES_DIR),
    "query_count": len(benchmark_queries),
    "warmup_runs": WARMUP_RUNS,
    "repeats": REPEATS,
    "vram_repeats_per_query": VRAM_REPEATS,
    "max_new_tokens": MAX_NEW_TOKENS,
    "max_model_len": MAX_MODEL_LEN,
    "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
    "kv_cache_block_size": KV_CACHE_BLOCK_SIZE,
    "kv_cache_blocks": KV_CACHE_BLOCKS,
    "versions": {package: version(package) for package in ("vllm", "torch", "transformers", "bitsandbytes", "nvidia-ml-py")},
    "vllm_version": version("vllm"),
    "measurement": {
        "load": "local snapshot; initialize processor and vLLM engine before benchmark warm-up",
        "warmup": "one request per query on each warm-up pass",
        "latency": "one synchronous vLLM generate call; prepared image and prompt; excludes parsing",
        "p95": "nearest rank over all measured queries and repetitions",
        "tokens_per_second": "median of per-trial output_tokens / seconds",
        "temperature": 0.0,
        "prefix_cache": False,
        "multimodal_processor_cache": False,
        "vram": ("separate single-request window for each query and VRAM repetition; NVML device memory"
                 if VRAM_REPEATS else "one additional inference of the first query after warm-up; NVML device memory"),
        "vram_sample_interval_seconds": 0.02,
    },
    "available_gpus": gpu_info,
    "gpu_info_by_index": gpus_by_index,
    "selected_gpu_ids": gpu_ids,
    "cases": dict(selected_cases),
}
(RUN_DIR / "run_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

def write_csv(path, rows, fields):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def vram_table_row(row):
    if row["status"] != "ok":
        return row
    if "infer_vram_peak_mib" not in row or row.get("infer_vram_error"):
        return {**row, "status": "vram_error", "details": row.get("infer_vram_error") or "Missing NVML reading."}
    return row

VRAM_SAMPLE_INTERVAL_SECONDS = 0.5

def read_vram(devices):
    command = ["nvidia-smi", "-i", ",".join(devices),
               "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
    try:
        output = subprocess.check_output(command, text=True, timeout=3, stderr=subprocess.DEVNULL)
        readings = {index.strip(): int(memory.strip())
                    for index, memory in (line.split(",") for line in output.splitlines())}
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return {device: readings[device] for device in devices} if all(device in readings for device in devices) else None

@contextmanager
def monitor_vram(devices):
    baseline = read_vram(devices)
    stop = Event()
    peaks = {}
    highest_total = None
    sample_count = 0
    metrics = {}

    def poll():
        nonlocal highest_total, sample_count
        while not stop.is_set():
            readings = read_vram(devices)
            if readings is not None:
                sample_count += 1
                total = sum(readings.values())
                highest_total = total if highest_total is None else max(highest_total, total)
                for device, used in readings.items():
                    peaks[device] = max(peaks.get(device, used), used)
            stop.wait(VRAM_SAMPLE_INTERVAL_SECONDS)

    sampler = Thread(target=poll, name="vram-sampler", daemon=True)
    sampler.start()
    try:
        yield metrics
    finally:
        stop.set()
        sampler.join()
        baseline_total = sum(baseline.values()) if baseline is not None else None
        increase = (max(0, highest_total - baseline_total)
                    if highest_total is not None and baseline_total is not None else None)
        metrics.update(vram_baseline_mib=baseline_total, vram_peak_mib=highest_total,
                       vram_increase_mib=increase, vram_peak_by_gpu_mib=json.dumps(peaks) if peaks else None,
                       vram_samples=sample_count)

def run_case(case, spec, cache_dir):
    kernels = ("triton", "cuda") if spec["quantization"] == "awq" else (None,)
    errors = []
    for kernel in kernels:
        try:
            result = run_worker(case, {**spec, "awq_kernel": kernel}, cache_dir)
            return result, kernel
        except RuntimeError as error:
            errors.append(str(error))
            if kernel == "triton":
                print(f"{case}: Triton thất bại. Thử kernel CUDA trong tiến trình mới.", flush=True)
    raise RuntimeError("\n".join(errors))

def run_worker(case, spec, cache_dir):
    name = f'{case}-{spec["awq_kernel"]}' if spec["awq_kernel"] else case
    config_path = RUN_DIR / f"{name}.config.json"
    result_path = RUN_DIR / f"{name}.json"
    log_path = RUN_DIR / f"{name}.log"
    devices = gpu_ids[:spec["gpus"]]
    config = {
        **spec,
        "gpu_ids": devices,
        "gpu_uuids": [gpus_by_index[device]["uuid"] for device in devices],
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    # Prevent a result from a previous attempt at this case from being reused after an error.
    result_path.unlink(missing_ok=True)
    # vLLM 0.10.2 expects numeric indices when mapping CUDA devices to NVML.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(devices),
               CUDA_DEVICE_ORDER="PCI_BUS_ID", VLLM_USE_V1="0", VLLM_ATTENTION_BACKEND="XFORMERS",
               VLLM_WORKER_MULTIPROC_METHOD="spawn", HF_HOME=cache_dir, PYTHONUNBUFFERED="1",
               HF_HUB_CACHE=str(Path(cache_dir) / "hub"), PYTHONNOUSERSITE="1")
    env["VLLM_CACHE_ROOT"] = str(RUN_DIR / "runtime-cache" / name / "vllm")
    env["TRITON_CACHE_DIR"] = str(RUN_DIR / "runtime-cache" / name / "triton")
    for key in ("PYTHONPATH", "TRANSFORMERS_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_XET_CACHE", "VLLM_USE_TRITON_AWQ"):
        env.pop(key, None)
    if spec["awq_kernel"] is not None:
        env["VLLM_USE_TRITON_AWQ"] = "1" if spec["awq_kernel"] == "triton" else "0"
    vram = {}
    try:
        with log_path.open("w", encoding="utf-8") as log, monitor_vram(devices) as vram:
            process = subprocess.Popen(
                [sys.executable, str(WORKER), str(config_path), str(result_path)],
                cwd=WORK_DIR, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                returncode = process.wait(timeout=CASE_TIMEOUT_MINUTES * 60)
            finally:
                # The worker can start tensor-parallel subprocesses. Clean up the entire session.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    finally:
        # Keep telemetry for unsuccessful attempts as well, including AWQ retries.
        (RUN_DIR / f"{name}.vram.json").write_text(json.dumps(vram, indent=2), encoding="utf-8")
    if returncode or not result_path.is_file():
        excerpt = log_path.read_text(encoding="utf-8", errors="replace")[-1400:]
        raise RuntimeError(f"Worker exit={returncode}. Log {log_path.name}\n{excerpt}")
    return {**json.loads(result_path.read_text(encoding="utf-8")), "vram": vram}

def collect_query_outputs(samples, queries, repeats):
    per_query = {query["query_id"]: [] for query in queries}
    for sample in samples:
        per_query[sample["query_id"]].append(sample)
    results = []
    for query_id, trials in per_query.items():
        if [trial["trial"] for trial in trials] != list(range(1, repeats + 1)):
            raise ValueError(f"Lượt đo thiếu hoặc bị trùng cho {query_id}.")
        first = trials[0]
        results.append({
            "query_id": query_id,
            "raw_response": first["text"],
            "parsed_response": first["parsed_response"],
            "parse_status": first["parse_status"],
            "finish_reason": first["finish_reason"],
            "input_tokens": first["input_tokens"],
            "output_tokens": first["output_tokens"],
            "median_seconds": median(trial["seconds"] for trial in trials),
            "trials": [
                {key: value for key, value in trial.items() if key != "query_id"}
                for trial in trials
            ],
        })
    return results

def save_results(payload):
    temp_results = RESULTS.with_suffix(".tmp")
    temp_results.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_results.replace(RESULTS)

results_payload = {
    "schema_version": 1,
    "benchmark": metadata,
    "queries": benchmark_queries,
    "cases": {case: {"status": "pending", "responses": []} for case, _ in selected_cases},
}
save_results(results_payload)
summary_rows, trial_rows = [], []
cache_dir = os.environ["HF_HOME"]
for case, (model_id, runtime, quantization, gpus) in selected_cases:
    row = {"case": case, "model_id": model_id, "runtime": runtime,
           "quantization": quantization or "fp16", "gpus": gpus,
           "gpu_name": " / ".join(gpus_by_index[device]["name"] for device in gpu_ids[:gpus])}
    responses = []
    vram_trials = []
    print("Đang chạy", case, flush=True)
    if len(gpu_ids) < gpus:
        row.update(status="skipped", details=f"Cần {gpus} GPU khả dụng.")
    else:
        spec = {"model_id": model_id, "runtime": runtime, "quantization": quantization,
                "gpus": gpus, "queries": benchmark_queries,
                "warmup_runs": WARMUP_RUNS, "repeats": REPEATS, "max_tokens": MAX_NEW_TOKENS,
                "vram_repeats": VRAM_REPEATS,
                "max_model_len": MAX_MODEL_LEN, "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
                "kv_cache_block_size": KV_CACHE_BLOCK_SIZE, "kv_cache_blocks": KV_CACHE_BLOCKS}
        try:
            result, kernel = run_case(case, spec, cache_dir)
            row.update(result["vram"])
            row.update(result["vllm_memory"])
            if "vllm_memory_by_rank" in row:
                row["vllm_memory_by_rank"] = json.dumps(row["vllm_memory_by_rank"])
            single_vram = result["single_inference_vram"]
            row.update(single_vram)
            if "infer_vram_peak_by_gpu_mib" in single_vram:
                row["infer_vram_peak_by_gpu_mib"] = json.dumps(single_vram["infer_vram_peak_by_gpu_mib"])
            samples = result["samples"]
            responses = collect_query_outputs(samples, benchmark_queries, REPEATS)
            vram_trials = result.get("vram_trials", [])
            seconds = [sample["seconds"] for sample in samples]
            tokens = [sample["output_tokens"] for sample in samples]
            row.update(status="ok", awq_kernel=kernel, query_count=len(responses), load_seconds=result["load_seconds"],
                       model_revision=result["model_revision"], snapshot_seconds=result["snapshot_seconds"],
                       successful_trials=len(samples), p95_seconds=sorted(seconds)[ceil(.95 * len(seconds)) - 1],
                       mean_seconds=mean(seconds), median_seconds=median(seconds),
                       min_seconds=min(seconds), max_seconds=max(seconds),
                       median_output_tokens=median(tokens),
                       hit_output_limit_count=sum(token_count >= MAX_NEW_TOKENS for token_count in tokens),
                       median_tokens_per_second=median(t / s for t, s in zip(tokens, seconds)))
            trial_rows.extend({"case": case, **{key: sample[key] for key in trial_columns[1:]}}
                              for sample in samples)
        except subprocess.TimeoutExpired:
            row.update(status="timeout", details=f"Vượt {CASE_TIMEOUT_MINUTES} phút. Xem log bắt đầu bằng {case}.")
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            row.update(status="error", details=str(error))
    summary_rows.append(row)
    results_payload["cases"][case] = {**row, "responses": responses}
    if VRAM_REPEATS:
        results_payload["cases"][case]["vram_trials"] = vram_trials
    save_results(results_payload)
    write_csv(SUMMARY, summary_rows, summary_columns)
    write_csv(TRIALS, trial_rows, trial_columns)
    write_csv(TABLE_LATENCY, summary_rows, latency_columns)
    write_csv(TABLE_VRAM, [vram_table_row(result_row) for result_row in summary_rows], vram_columns)
    result_text = f"{row['median_seconds']:.3f} giây" if row["status"] == "ok" else row["details"]
    print(case, row["status"], result_text, flush=True)

vram_rows = [vram_table_row(row) for row in summary_rows]
for row in vram_rows:
    if row["status"] == "ok":
        print(f"{row['case']}: {row['infer_vram_peak_mib']:.2f} MiB, {row['infer_vram_samples']} mẫu NVML")
    else:
        print(f"{row['case']}: {row['status']} | {row.get('details', '')}")
print("Bảng tổng hợp:", SUMMARY)
print("Từng lần đo:", TRIALS)
print("JSON để chấm ngữ nghĩa:", RESULTS)
print("Bảng 4.9:", TABLE_LATENCY)
print("Bảng 4.10:", TABLE_VRAM)

if VRAM_REPEATS:
    from qwen_thesis_report import build_report

    if not build_report(RUN_DIR, results_payload, IMAGES_DIR, VRAM_REPEATS):
        raise SystemExit(1)
elif any(row["status"] != "ok" for row in vram_rows):
    raise SystemExit(1)
