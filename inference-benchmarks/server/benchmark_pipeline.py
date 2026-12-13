import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MCOT_DATA_DIR", Path.home() / "mcot-data"))
def dataset_file(root, pattern):
    direct = root / pattern
    if direct.is_file() and direct.stat().st_size > 0:
        return direct
    matches = sorted(path for path in root.rglob(pattern) if path.is_file() and path.stat().st_size > 0)
    if not matches:
        raise FileNotFoundError(f"Thiếu tệp hợp lệ '{pattern}' trong {root}.")
    if len(matches) > 1:
        raise RuntimeError(f"Có nhiều tệp '{pattern}' trong {root}: {matches}.")
    return matches[0]


def inspect_gpus():
    import pynvml as nvml

    def text(value):
        return value.decode("utf-8") if isinstance(value, bytes) else value

    try:
        nvml.nvmlInit()
        try:
            count = nvml.nvmlDeviceGetCount()
            if count != 1:
                raise RuntimeError(f"Expected a dedicated instance with one physical GPU, found {count}.")
            devices = []
            for index in range(count):
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
                devices.append({
                    "index": index,
                    "name": text(nvml.nvmlDeviceGetName(handle)),
                    "uuid": text(nvml.nvmlDeviceGetUUID(handle)),
                    "total_mib": nvml.nvmlDeviceGetMemoryInfo(handle).total / (1024 ** 2),
                })
            return devices
        finally:
            nvml.nvmlShutdown()
    except nvml.NVMLError as error:
        raise RuntimeError(
            f"NVML cannot read the NVIDIA driver: {error}"
        ) from error


gpu_devices = inspect_gpus()
for device in gpu_devices:
    print(f"GPU {device['index']}: {device['name']} ({device['total_mib']:.0f} MiB, {device['uuid']})")

images_dir = DATA / "fashion-iq-images"
weights_dir = DATA / "mcot-mvs-weights-full"
category = os.environ.get("MCOT_CATEGORY", "toptee")
default_galleries = {
    "dress": DATA / "mcot-vectors/gallery_dress_vectors.pt",
    "toptee": DATA / "mcot-vectors-toptee/gallery_toptee_vectors.runtime.pt",
}
if category not in default_galleries:
    raise ValueError("MCOT_CATEGORY must be dress or toptee.")
gallery_path = Path(os.environ.get("MCOT_GALLERY_PATH", default_galleries[category]))
if not gallery_path.is_file() or not gallery_path.stat().st_size:
    raise FileNotFoundError(f"Missing gallery: {gallery_path}")
MODEL_CASES = [
    ("3b-gptq-int4", "hfl/Qwen2.5-VL-3B-Instruct-GPTQ-Int4"),
]
MODEL_REVISIONS = {}  # Optional: copy model ID -> SHA from an earlier benchmark_config.json.
BATCH_SIZES = (1, 2, 4, 6, 8)
REPEATS = 20
WARMUP_RUNS = 2
QWEN_VRAM_REPEATS = 5
QWEN_MAX_TOKENS = 256
QWEN_TEMPERATURE = 0.2
QWEN_SEED = 0
TOP_K = 5
VLLM_GPU_MEMORY_UTILIZATION = float(os.environ["MCOT_VLLM_GPU_MEMORY_UTILIZATION"])
MIN_FREE_MIB = 1024
MAX_P95_SECONDS = None
STARTUP_TIMEOUT_SECONDS = int(os.environ.get("MCOT_STARTUP_TIMEOUT", "1200"))
REQUEST_TIMEOUT_SECONDS = 180
VRAM_SAMPLE_SECONDS = 0.020

caption_path = ROOT / "data/fiq/fashionIQ_dataset/captions" / f"cap.{category}.val.json"
annotations = json.loads(caption_path.read_text(encoding="utf-8"))
query_specs = [
    (f"{category}-val-{index:04d}", f"{row['candidate']}.png",
     ". ".join(text.strip().rstrip(".") for text in row["captions"]) + ".")
    for index, row in enumerate(annotations[:max(BATCH_SIZES)], start=1)
]
queries = [(query_id, dataset_file(images_dir, name), text) for query_id, name, text in query_specs]
qwen_probe_id, qwen_probe_image, qwen_probe_text = queries[0]

if not BATCH_SIZES or tuple(sorted(set(BATCH_SIZES))) != BATCH_SIZES:
    raise ValueError("Các mức batch phải tăng dần và không trùng.")
if BATCH_SIZES[0] < 1 or BATCH_SIZES[-1] > len({path for _, path, _ in queries}):
    raise ValueError("Cần đủ ảnh riêng biệt cho batch lớn nhất.")
if min(REPEATS, WARMUP_RUNS, QWEN_VRAM_REPEATS, QWEN_MAX_TOKENS) < 1 or VRAM_SAMPLE_SECONDS <= 0:
    raise ValueError("Kiểm tra số lượt, giới hạn token và khoảng lấy mẫu.")
if not 0 < VLLM_GPU_MEMORY_UTILIZATION < 1:
    raise ValueError("Ngân sách VRAM vLLM phải nằm trong khoảng (0, 1).")
working_dir = Path(os.environ["MCOT_RESULTS_DIR"])

required_weights = {
    "SAM2": "sam2.1_hiera_large.pt",
    "RAM++": "ram_plus_swin_large_14m.pth",
    "CIR": f"{category}.pt",
}
weight_paths = {name: dataset_file(weights_dir, filename) for name, filename in required_weights.items()}
for name, path in weight_paths.items():
    print(f"{name}: {path}")
print(f"Gallery: {gallery_path}")
print(f"Qwen riêng: {qwen_probe_image}")
for query_id, image_path, _ in queries:
    print(f"{query_id}: {image_path}")

os.environ["MCOT_WEIGHTS_DIR"] = str(weights_dir)
os.environ["MCOT_SAM_CHECKPOINT"] = str(weight_paths["SAM2"])
os.environ["MCOT_RAM_CHECKPOINT"] = str(weight_paths["RAM++"])
print(f"Dataset trọng số dùng cho setup: {weights_dir}")


import hashlib
import math
import re
import secrets
import signal
import socket
import time
from contextlib import ExitStack, contextmanager, suppress
from statistics import mean, median
from threading import Event, Thread

import pandas as pd
import pynvml as nvml
import requests

base_url = "http://127.0.0.1:8000"
vllm_host = os.environ.get("MCOT_VLLM_HOST", "127.0.0.1")
vllm_url = os.environ.get("MCOT_VLLM_LOCAL_URL", "http://127.0.0.1:8001/v1")
repo_dir = ROOT
backend_python = ROOT / ".venvs/backend/bin/python"
vllm_python = ROOT / ".venvs/vllm/bin/python"
backend_file = ROOT / "server/app.py"
launcher = ROOT / "server/vllm.sh"

def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def recheck_ports():
    for host, port in (("127.0.0.1", 8000), (vllm_host, 8001)):
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        with socket.socket(family) as probe:
            if probe.connect_ex((host, port)) == 0:
                raise RuntimeError(f"Cổng {host}:{port} đã được dùng. Dừng service đang chạy hoặc dùng phiên riêng.")


for required in (backend_python, vllm_python, backend_file, launcher):
    if not required.is_file():
        raise RuntimeError(f"Thiếu {required}. Chạy server/setup.sh trước.")
recheck_ports()

run_dir = working_dir / ("pipeline-batch-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f"))
run_dir.mkdir(parents=True, exist_ok=False)

def uses_pinned_version(installed, expected):
    if expected in {"0.9.2", "0.0.30"}:
        return installed in {expected, f"{expected}+cu126"}
    return installed == expected


def package_versions(python, packages):
    code = "import importlib.metadata as m, json, sys; print(json.dumps({p: m.version(p) for p in sys.argv[1:]}))"
    output = subprocess.check_output([str(python), "-c", code, *packages], text=True)
    return json.loads(output)


backend_versions = package_versions(backend_python, ("fastapi", "torch", "openai", "transformers"))
vllm_versions = package_versions(vllm_python, ("fastapi", "torch", "torchvision", "vllm", "xformers", "transformers"))
expected_backend = {"fastapi": "0.115.14", "openai": "1.93.0"}
expected_vllm = {"fastapi": "0.115.14", "torch": "2.7.0+cu126", "torchvision": "0.22.0+cu126",
                 "vllm": "0.9.2", "xformers": "0.0.30", "transformers": "4.53.3"}
mismatches = {
    f"{env_name}.{package}": {"expected": version, "installed": actual.get(package)}
    for env_name, expected, actual in (("backend", expected_backend, backend_versions),
                                       ("vllm", expected_vllm, vllm_versions))
    for package, version in expected.items() if not uses_pinned_version(actual.get(package), version)
}
if mismatches:
    raise RuntimeError(f"Môi trường không khớp cấu hình benchmark. Chạy lại server/setup.sh. Chi tiết: {mismatches}")

def check_cuda_env(python, uuids, label):
    probe = """
import sys
import torch

expected = int(sys.argv[1])
if not torch.cuda.is_available() or torch.cuda.device_count() != expected:
    raise SystemExit(f"CUDA devices: {torch.cuda.device_count()}; expected {expected}")
for idx in range(expected):
    if torch.cuda.get_device_capability(idx) < (7, 5):
        raise SystemExit(f"GPU {idx} has unsupported compute capability.")
    value = torch.zeros(1, device=f"cuda:{idx}")
    torch.cuda.synchronize(idx)
    print(f"cuda:{idx} {torch.cuda.get_device_name(idx)} | torch {torch.__version__} | CUDA {torch.version.cuda}")
"""
    env = {**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1",
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(uuids)}
    print(f"Kiểm tra CUDA môi trường {label}:", flush=True)
    try:
        subprocess.run([str(python), "-c", probe, str(len(uuids))], env=env, check=True, timeout=90)
    except (subprocess.SubprocessError, OSError) as error:
        raise RuntimeError(f"Môi trường {label} không chạy được CUDA. Kiểm tra driver và môi trường trên server.") from error


configured_uuids = [gpu["uuid"] for gpu in gpu_devices]
check_cuda_env(backend_python, configured_uuids, "backend")
check_cuda_env(vllm_python, configured_uuids, "vLLM")


# Keep model files on disk across candidates. Pin each model revision for all processes in this run.
def resolve_revision(model_id):
    code = "from huggingface_hub import HfApi; import sys; print(HfApi().model_info(sys.argv[1], timeout=15).sha)"
    revision = MODEL_REVISIONS.get(model_id)
    if revision is None:
        revision = subprocess.check_output([str(vllm_python), "-c", code, model_id], text=True, timeout=30).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RuntimeError(f"Không xác định được revision của {model_id}.")
    return revision


revisions = {model_id: resolve_revision(model_id) for _, model_id in MODEL_CASES}
api_key, jwt_secret = secrets.token_urlsafe(24), secrets.token_urlsafe(32)
query_inputs = [(query_id, path.name, path.read_bytes(), text) for query_id, path, text in queries]
qwen_probe_messages = json.loads(subprocess.check_output(
    [str(backend_python), str(backend_file), str(qwen_probe_image), qwen_probe_text], encoding="utf-8",
    env={**os.environ, "PYTHONPATH": "", "PYTHONNOUSERSITE": "1", "CUDA_VISIBLE_DEVICES": ""},
))
nvml.nvmlInit()
gpu_handles = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(len(configured_uuids))]
def nvml_text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else value


gpu_uuids = [nvml_text(nvml.nvmlDeviceGetUUID(handle)) for handle in gpu_handles]
if gpu_uuids != configured_uuids:
    nvml.nvmlShutdown()
    raise RuntimeError("GPU đã thay đổi khi chuẩn bị benchmark.")
mib = 1024 ** 2
metadata = {
    "schema_version": 2,
    "repo_commit": subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip(),
    "backend_sha256": hashlib.sha256(backend_file.read_bytes()).hexdigest(),
    "extractor_sha256": hashlib.sha256((repo_dir / "src/vllm_extractor.py").read_bytes()).hexdigest(),
    "launcher_sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
    "backend_versions": backend_versions, "vllm_versions": vllm_versions,
    "gpu_info": gpu_devices, "gpu_uuids": gpu_uuids,
    "driver_version": nvml_text(nvml.nvmlSystemGetDriverVersion()),
    "vllm_url": vllm_url,
    "kernel_nvml_package": package_versions(sys.executable, ("nvidia-ml-py",)),
    "placement": {"gpu0": "Qwen + Segment + CIR", "qwen_only": "gpu0"},
    "model_cases": [{"case": case, "model_id": model, "revision": revisions[model]} for case, model in MODEL_CASES],
    "checkpoints": {name: {"path": str(path), "bytes": path.stat().st_size} for name, path in weight_paths.items()},
    "category": category, "query_split": "val",
    "gallery": {"path": str(gallery_path), "bytes": gallery_path.stat().st_size},
    "inputs": [
        {"query_id": qid, "image": name, "sha256": hashlib.sha256(content).hexdigest(), "text": text}
        for qid, name, content, text in query_inputs
    ],
    "pipeline_query_policy": "first batch_size distinct inputs, fixed across warm-up and trials",
    "qwen_probe": {
        "query_id": qwen_probe_id, "image": qwen_probe_image.name, "text": qwen_probe_text,
        "image_sha256": hashlib.sha256(qwen_probe_image.read_bytes()).hexdigest(),
        "repeats": QWEN_VRAM_REPEATS,
    },
    "sampling": {"temperature": QWEN_TEMPERATURE, "seed": QWEN_SEED, "max_tokens": QWEN_MAX_TOKENS,
                 "generation_config": "vllm"},
    "cache": {"prefix": False, "multimodal_preprocessing": False,
              "weight_download": "reuse pinned Hugging Face snapshot; startup excluded",
              "compilation": "separate directories per candidate; warm-up excluded"},
    "vram": {
        "method": "NVML device bytes; in-window periodic samples", "sample_seconds": VRAM_SAMPLE_SECONDS,
        "sample_layout": "[monotonic_start_s, monotonic_end_s, [[gpu0_used_bytes, gpu0_free_bytes]]]",
        "minimum_samples_per_window": 2,
    },
    "batch_sizes": list(BATCH_SIZES), "repeats": REPEATS, "warmup_runs": WARMUP_RUNS,
    "top_k": TOP_K, "memory_utilization": VLLM_GPU_MEMORY_UTILIZATION, "max_model_len": 2048,
    "min_free_mib": MIN_FREE_MIB, "max_p95_seconds": MAX_P95_SECONDS,
}
write_json(run_dir / "benchmark_config.json", metadata)


def ensure_idle_gpus():
    deadline = time.monotonic() + 20
    while True:
        pids = [process.pid for handle in gpu_handles for process in nvml.nvmlDeviceGetComputeRunningProcesses(handle)]
        if not pids:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPU còn tiến trình tính toán {sorted(set(pids))}. Dừng service trước khi benchmark.")
        time.sleep(0.5)


def read_gpu_memory():
    infos = [nvml.nvmlDeviceGetMemoryInfo(handle) for handle in gpu_handles]
    return [(memory.used, memory.free) for memory in infos]


@contextmanager
def monitor_vram(sample_seconds=VRAM_SAMPLE_SECONDS):
    baseline = read_gpu_memory()
    samples, errors = [], []
    utilization_samples = []
    stop, ready = Event(), Event()
    report = {}

    def sample():
        ready.set()
        while not stop.is_set():
            try:
                start = time.perf_counter()
                reading = read_gpu_memory()
                samples.append((start, time.perf_counter(), reading))
            except nvml.NVMLError as error:
                errors.append(str(error))
                break
            started = time.perf_counter()
            gpu_percent = []
            for handle in gpu_handles:
                try:
                    gpu_percent.append(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                except nvml.NVMLError:
                    gpu_percent.append(None)
            utilization_samples.append((started, time.perf_counter(), gpu_percent))
            stop.wait(sample_seconds)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    ready.wait()
    try:
        yield report
    finally:
        stop.set()
        thread.join()
        window = report.pop("_window", None)
        inside = [(started, ended, memory) for started, ended, memory in samples
                  if window is not None and window[0] <= started <= ended <= window[1]]
        report["vram_samples"] = len(inside)
        report["vram_status"] = "ok" if len(inside) >= 2 and not errors else "missing"
        utilization_inside = [(started, ended, values) for started, ended, values in utilization_samples
                              if window is not None and window[0] <= started <= ended <= window[1]]
        report["_vram_raw"] = {
            "baseline": baseline, "http_window": window, "samples": inside,
            "gpu_utilization_samples": utilization_inside,
        }
        for gpu in range(len(gpu_handles)):
            values = [point[gpu] for _, _, point in utilization_inside if point[gpu] is not None]
            report[f"gpu{gpu}_utilization_samples"] = len(values)
            if values:
                report[f"gpu{gpu}_utilization_median_pct"] = median(values)
                report[f"gpu{gpu}_utilization_peak_pct"] = max(values)
        if report["vram_status"] != "ok":
            report["vram_error"] = "; ".join(errors) if errors else "Fewer than two complete NVML samples inside HTTP interval"
        else:
            report["vram_sample_max_gap_ms"] = 1000 * max(
                b - a for a, b in zip(
                    [window[0], *[point[1] for point in inside]], [*[point[1] for point in inside], window[1]]
                )
            )
            for gpu in range(len(gpu_handles)):
                ready_bytes = baseline[gpu][0]
                peak_bytes = max(point[gpu][0] for _, _, point in inside)
                report.update({
                    f"gpu{gpu}_ready_mib": ready_bytes / mib,
                    f"gpu{gpu}_peak_mib": peak_bytes / mib,
                    f"gpu{gpu}_extra_mib": max(0, peak_bytes - ready_bytes) / mib,
                    f"gpu{gpu}_min_free_mib": min(point[gpu][1] for _, _, point in inside) / mib,
                })
            report["total_peak_mib"] = max(sum(used for used, _ in point) for _, _, point in inside) / mib


def measured_post(session, url, **kwargs):
    with monitor_vram() as memory:
        start = time.perf_counter()
        try:
            response = session.post(url, timeout=(5, REQUEST_TIMEOUT_SECONDS), **kwargs)
        except requests.RequestException as error:
            response, failure = None, error
        else:
            failure = None
        finally:
            end = time.perf_counter()
            memory["_window"] = (start, end)
    return response, end - start, memory, failure


@contextmanager
def local_process(command, log_path, env):
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=ROOT / "server", env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield process
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            # vLLM may have spawned subprocesses that outlive the parent.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)


def log_tail(path, size=6000):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - size))
        return stream.read().decode("utf-8", errors="replace")


def wait_http(process, url, log_path, *, method="GET", headers=None):
    started = time.monotonic()
    deadline = started + STARTUP_TIMEOUT_SECONDS
    next_report = started
    previous_line = None
    with requests.Session() as session:
        session.trust_env = False  # Local requests must bypass notebook proxy settings.
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Tiến trình thoát khi khởi động, exit code {process.returncode}. Log: {log_path}")
            try:
                response = session.request(method, url, headers=headers, timeout=3)
            except (requests.ConnectionError, requests.Timeout):
                response = None
            if response is not None:
                if response.ok:
                    return response
                if response.status_code != 503:
                    response.raise_for_status()
                    raise RuntimeError(f"HTTP {response.status_code} trong lúc khởi động: {url}")
            now = time.monotonic()
            last_line = next((line.strip() for line in reversed(log_tail(log_path).splitlines()) if line.strip()), "")
            if last_line != previous_line or now >= next_report:
                print(f"  [{now - started:.0f}s] {log_path.name}: {last_line or 'đang khởi động'}", flush=True)
                previous_line = last_line
                next_report = now + 30
            time.sleep(2)
    raise TimeoutError(f"Quá thời gian khởi động: {url}. Log: {log_path}")


STAGES = ("lock_wait", "segment", "mcot", "branches", "cir", "rank", "total")
TABLE_47_STAGES = {
    "lock_wait": "Chờ khóa GPU",
    "segment": "Phân đoạn và đặc trưng vùng", "mcot": "Nhánh Qwen qua API",
    "branches": "Hai nhánh song song", "cir": "CIR", "rank": "Xếp hạng",
    "total": "Tổng FastAPI",
}


def timing_fields(header):
    fields = {}
    for item in header.split(","):
        name, delimiter, value = item.strip().partition(";dur=")
        if delimiter and name in STAGES:
            if name in fields:
                raise ValueError(f"Duplicate Server-Timing field: {name}")
            fields[name] = float(value)
    if set(fields) != set(STAGES) or any(not math.isfinite(v) or v < 0 for v in fields.values()):
        raise ValueError("Thiếu hoặc sai giá trị Server-Timing.")
    if fields["branches"] + 0.01 < max(fields["segment"], fields["mcot"]):
        raise ValueError("Thời gian hai nhánh nhỏ hơn thời gian thành phần.")
    return {f"server_{name}_ms": value for name, value in fields.items()}


def require_usage(diagnostic):
    for key in ("prompt_tokens", "completion_tokens"):
        value = diagnostic[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"Thiếu số token vLLM: {key}")
    if not diagnostic["finish_reason"]:
        raise ValueError("Thiếu finish_reason của vLLM.")
    if diagnostic["cached_prompt_tokens"] not in (None, 0):
        raise ValueError("Phát hiện prefix cache hit trong lần đo yêu cầu tắt cache.")
    diagnostic["hit_output_limit"] = (
        diagnostic["finish_reason"] == "length" and diagnostic["completion_tokens"] == QWEN_MAX_TOKENS
    )
    diagnostic["length_below_output_limit"] = (
        diagnostic["finish_reason"] == "length" and diagnostic["completion_tokens"] < QWEN_MAX_TOKENS
    )
    return diagnostic


def pipeline_request(session, batch_size):
    batch = query_inputs[:batch_size]
    form = [("batch_size", str(batch_size)), ("top_k", str(TOP_K))]
    form.extend(("texts", text) for _, _, _, text in batch)
    files = [("images", (name, content, "image/png")) for _, name, content, _ in batch]
    response, latency, memory, error = measured_post(session, f"{base_url}/api/list/batch", data=form, files=files)
    result = {"latency_seconds": latency}
    diagnostics = []
    if error is None:
        result["http_status"] = response.status_code
        try:
            response.raise_for_status()
            payload = response.json()
            if payload["batch_size"] != batch_size or payload["processing_batch_size"] != batch_size:
                raise ValueError("Kích thước nhóm xử lý khác kích thước gửi.")
            items = payload["results"]
            if [item["query_text"] for item in items] != [text for _, _, _, text in batch]:
                raise ValueError("Số lượng hoặc thứ tự truy vấn sai.")
            if any(len(item["results"]) != TOP_K for item in items):
                raise ValueError("Service trả thiếu kết quả Top-K.")
            timings = timing_fields(response.headers.get("Server-Timing", ""))
            trace_id = response.headers["X-Benchmark-Trace"]
            trace_response = session.get(f"{base_url}/benchmark/trace/{trace_id}", timeout=5)
            trace_response.raise_for_status()
            raw_diagnostics = trace_response.json()
            if len(raw_diagnostics) != batch_size:
                raise ValueError("Thiếu telemetry Qwen theo truy vấn.")
            for index, ((query_id, name, _, _), diagnostic) in enumerate(zip(batch, raw_diagnostics, strict=True), 1):
                if diagnostic["api_ms"] < 0 or diagnostic["extract_ms"] < diagnostic["api_ms"]:
                    raise ValueError("Sai phạm vi đo thời gian Qwen.")
                diagnostics.append(require_usage({**diagnostic, "query_index": index, "query_id": query_id, "image": name}))
            if not math.isclose(max(d["extract_ms"] for d in diagnostics), timings["server_mcot_ms"], abs_tol=0.001):
                raise ValueError("Server-Timing Qwen không khớp thời gian từng truy vấn.")
            if timings["server_total_ms"] > latency * 1000 + 1:
                raise ValueError("Thời gian máy chủ lớn hơn khoảng đo HTTP.")
            result.update(timings, batch_size_actual=batch_size, queries_per_second=batch_size / latency,
                          qwen_output_tokens=sum(d["completion_tokens"] for d in diagnostics),
                          qwen_output_limited_queries=sum(d["hit_output_limit"] for d in diagnostics),
                          qwen_valid_json_queries=sum(d["raw_json_ok"] for d in diagnostics))
        except (KeyError, TypeError, ValueError, requests.RequestException) as exc:
            error = exc
    return result, memory, diagnostics, error


def qwen_only_request(session, model_id):
    payload = {"model": model_id, "messages": qwen_probe_messages,
               "temperature": QWEN_TEMPERATURE, "max_tokens": QWEN_MAX_TOKENS, "seed": QWEN_SEED}
    response, latency, memory, error = measured_post(
        session, f"{vllm_url}/chat/completions", json=payload, headers={"Authorization": "Bearer EMPTY"},
    )
    result, diagnostics = {"latency_seconds": latency}, []
    if error is None:
        result["http_status"] = response.status_code
        try:
            response.raise_for_status()
            data = response.json()
            usage = data["usage"]
            choices = data["choices"]
            if len(choices) != 1:
                raise ValueError("vLLM phải trả một kết quả.")
            diagnostics.append(require_usage({
                "query_index": 1, "query_id": qwen_probe_id, "image": qwen_probe_image.name,
                "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                "cached_prompt_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "finish_reason": choices[0]["finish_reason"], "stop_reason": choices[0].get("stop_reason"),
                "vllm_request_id": data["id"], "api_ms": latency * 1000,
            }))
        except (KeyError, TypeError, ValueError, requests.RequestException) as exc:
            error = exc
    return result, memory, diagnostics, error


def error_status(error, log_paths, phase):
    text = "\n".join([str(error), *(log_tail(path, 16000) for path in log_paths)])
    if re.search(r"out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED", text, re.I):
        return "oom"
    if re.search(r"no available memory for the cache blocks|maximum number of tokens that can be stored in kv cache", text, re.I):
        return "kv_cache_limit"
    if isinstance(error, (TimeoutError, requests.Timeout)):
        return "startup_timeout" if phase.endswith("_startup") else "timeout"
    if phase.endswith("_startup"):
        return "startup_error"
    if isinstance(error, requests.HTTPError):
        return "http_error"
    return "invalid_result" if isinstance(error, (KeyError, TypeError, ValueError)) else "request_error"


summary_rows, pipeline_rows, qwen_rows, diagnostics_rows, table47, table48, table46 = [], [], [], [], [], [], []
samples_path = run_dir / "vram_samples.jsonl"

CSV_HEADERS = {
    "pipeline_batch_summary.csv": ["case", "model_id", "batch_size_requested", "status", "successful_trials"],
    "pipeline_batch_trials.csv": ["case", "batch_size_requested", "phase", "trial", "status"],
    "qwen_only_trials.csv": ["case", "phase", "trial", "status"],
    "qwen_query_telemetry.csv": ["case", "mode", "batch_size_requested", "phase", "trial", "query_id"],
    "table_4_6_qwen_vram.csv": ["case", "query_id", "status", "infer_vram_ready_mib", "infer_vram_peak_mib", "infer_vram_extra_mib"],
    "table_4_7_stage_timing.csv": ["case", "batch_size_actual", "stage", "median_seconds", "mean_seconds", "min_seconds", "max_seconds"],
    "table_4_8_pipeline_latency.csv": ["case", "batch_size_actual", "successful_trials", "median_seconds", "p95_seconds", "queries_per_second"],
}


def save_csv(filename, rows):
    frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=CSV_HEADERS[filename])
    target = run_dir / filename
    temp = target.with_suffix(".csv.tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(target)


def save_outputs():
    for name, rows in (
        ("pipeline_batch_summary.csv", summary_rows), ("pipeline_batch_trials.csv", pipeline_rows),
        ("qwen_only_trials.csv", qwen_rows), ("qwen_query_telemetry.csv", diagnostics_rows),
        ("table_4_6_qwen_vram.csv", table46), ("table_4_7_stage_timing.csv", table47),
        ("table_4_8_pipeline_latency.csv", table48),
    ):
        save_csv(name, rows)


def candidate_env(folder, model_id, batch_size):
    env = dict(os.environ)
    env.pop("MPLBACKEND", None)
    cache = folder / "runtime-cache"
    for part in ("cuda", "triton", "vllm"):
        (cache / part).mkdir(parents=True, exist_ok=True)
    env.update({
        "PYTHONPATH": "", "PYTHONUNBUFFERED": "1", "PYTHONNOUSERSITE": "1",
        # vLLM 0.9.2's NVML platform requires an integer device ordinal.
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0",
        "MCOT_VLLM_GPU": "0", "MCOT_BENCHMARK": "1",
        "CUDA_CACHE_PATH": str(cache / "cuda"), "TRITON_CACHE_DIR": str(cache / "triton"),
        "VLLM_CACHE_ROOT": str(cache / "vllm"),
        "MCOT_BATCH_SIZE": str(batch_size), "MCOT_BENCHMARK_MAX_ITEMS": str(BATCH_SIZES[-1]),
        "MCOT_VLLM_GPU_MEMORY_UTILIZATION": str(VLLM_GPU_MEMORY_UTILIZATION),
        "MCOT_SEARCH_API_KEY": api_key, "MCOT_SEARCH_JWT_SECRET": jwt_secret,
        "MCOT_CIR_CHECKPOINT": str(weight_paths["CIR"]), "MCOT_GALLERY_PATH": str(gallery_path),
        "MCOT_VLLM_BASE_URL": vllm_url, "MCOT_VLLM_API_KEY": "EMPTY",
        "MCOT_MODEL_NAME": model_id, "MCOT_MODEL_REVISION": revisions[model_id],
        "MCOT_BENCHMARK_MAX_TOKENS": str(QWEN_MAX_TOKENS),
        "MCOT_BENCHMARK_TEMPERATURE": str(QWEN_TEMPERATURE), "MCOT_BENCHMARK_SEED": str(QWEN_SEED),
    })
    no_proxy = env.get("no_proxy") or env.get("NO_PROXY") or ""
    env["no_proxy"] = env["NO_PROXY"] = ",".join(filter(None, (no_proxy, "localhost", "127.0.0.1", "::1")))
    return env


def record_trial(identity, phase, trial, result, memory, diagnostics, failure, logs, rows):
    tags = {**identity, "phase": phase, "trial": trial}
    trace = memory.pop("_vram_raw")
    with samples_path.open("a", encoding="utf-8") as handle:
        # Monotonic timestamps are comparable within this run. Memory stays in bytes.
        handle.write(json.dumps({**tags, **trace}, allow_nan=False) + "\n")
    status = "ok" if failure is None else error_status(failure, logs, phase)
    row = {**tags, **result, **memory, "status": status, "error": str(failure)[:1000] if failure else ""}
    rows.append(row)
    diagnostics_rows.extend({**tags, **d, "request_status": status} for d in diagnostics)
    return row


def stats(values):
    ordered = sorted(values)
    return {"median_seconds": median(ordered), "mean_seconds": mean(ordered),
            "min_seconds": ordered[0], "max_seconds": ordered[-1]}


def summarize_pipeline(identity, status, phase, startup, logs, details, measured):
    good = [row for row in measured if row["status"] == "ok"]
    result = {**identity, "status": status, "phase": phase, "startup_seconds": startup,
              "logs": str(logs), "details": details, "planned_trials": REPEATS, "successful_trials": len(good)}
    if not good:
        return result
    latencies = sorted(r["latency_seconds"] for r in good)
    result.update(stats(latencies))
    size = good[0]["batch_size_actual"]
    result.update(batch_size_actual=size, p95_seconds=latencies[math.ceil(0.95 * len(latencies)) - 1],
                  queries_per_second=sum(row["batch_size_actual"] for row in good) / sum(latencies),
                  qwen_api_branch_median_seconds=median(r["server_mcot_ms"] for r in good) / 1000,
                  outside_server_median_ms=median(1000 * r["latency_seconds"] - r["server_total_ms"] for r in good),
                  qwen_output_limited_queries=sum(r["qwen_output_limited_queries"] for r in good),
                  qwen_valid_json_queries=sum(r["qwen_valid_json_queries"] for r in good))
    for gpu in range(len(gpu_handles)):
        prefix = f"gpu{gpu}_utilization"
        utilization_trials = [r for r in good if r.get(f"{prefix}_samples", 0) >= 2]
        result[f"{prefix}_trials"] = len(utilization_trials)
        if utilization_trials:
            result[f"{prefix}_median_pct"] = median(r[f"{prefix}_median_pct"] for r in utilization_trials)
            result[f"{prefix}_peak_pct"] = max(r[f"{prefix}_peak_pct"] for r in utilization_trials)
    complete_vram = [r for r in good if r["vram_status"] == "ok"]
    result["vram_trials"] = len(complete_vram)
    if complete_vram:
        for gpu in range(len(gpu_handles)):
            result[f"gpu{gpu}_peak_mib"] = max(r[f"gpu{gpu}_peak_mib"] for r in complete_vram)
            result[f"gpu{gpu}_min_free_mib"] = min(r[f"gpu{gpu}_min_free_mib"] for r in complete_vram)
            result[f"gpu{gpu}_ready_mib"] = median(r[f"gpu{gpu}_ready_mib"] for r in complete_vram)
        result["total_peak_mib"] = max(r["total_peak_mib"] for r in complete_vram)
    result["meets_configured_limits"] = (
        status == "ok" and len(good) == REPEATS and len(complete_vram) == REPEATS
        and result["gpu0_min_free_mib"] >= MIN_FREE_MIB
        and (MAX_P95_SECONDS is None or result["p95_seconds"] <= MAX_P95_SECONDS)
    )
    if status == "ok" and len(good) == REPEATS:
        table48.append({**identity, "status": status, "batch_size_actual": size, "successful_trials": len(good),
                        **stats(latencies), "p95_seconds": result["p95_seconds"],
                        "qwen_api_branch_median_seconds": result["qwen_api_branch_median_seconds"],
                        "queries_per_second": result["queries_per_second"]})
        for stage, label in TABLE_47_STAGES.items():
            table47.append({**identity, "batch_size_actual": size, "stage": stage, "component": label,
                            "successful_trials": len(good),
                            **stats([r[f"server_{stage}_ms"] / 1000 for r in good])})
    return result


def summarize_qwen_only(identity, status, records, details):
    good = [row for row in records if row["status"] == "ok" and row["vram_status"] == "ok"]
    row = {**identity, "query_id": qwen_probe_id, "gpus": 1, "gpu_uuid": gpu_uuids[0], "status": status,
           "successful_vram_trials": len(good), "planned_trials": QWEN_VRAM_REPEATS, "details": details}
    if status == "ok" and len(good) == QWEN_VRAM_REPEATS:
        peak_trial = max(good, key=lambda r: r["gpu0_peak_mib"])
        row.update(peak_trial=peak_trial["trial"], infer_vram_ready_mib=peak_trial["gpu0_ready_mib"],
                   infer_vram_peak_mib=peak_trial["gpu0_peak_mib"], infer_vram_extra_mib=peak_trial["gpu0_extra_mib"],
                   max_paired_increase_mib=max(r["gpu0_extra_mib"] for r in good),
                   min_vram_samples=min(r["vram_samples"] for r in good))
    elif status == "ok":
        row["status"] = "incomplete_vram"
    return row


def save_vllm_metrics(session, folder, label):
    # Keep optional service histograms outside the timed request. They are process-level counters.
    try:
        response = session.get(f"{vllm_url.removesuffix('/v1')}/metrics", timeout=5)
        response.raise_for_status()
    except requests.RequestException as error:
        (folder / f"metrics_{label}.error.txt").write_text(str(error), encoding="utf-8")
    else:
        (folder / f"metrics_{label}.prom").write_text(response.text, encoding="utf-8")


def launch_candidate(processes, session, env, model_id, standalone, vllm_log, backend_log, timing):
    with monitor_vram(0.20) as memory:
        started = time.perf_counter()
        try:
            vllm = processes.enter_context(local_process(["bash", str(launcher), "serve-pipeline"], vllm_log, env))
            models = wait_http(vllm, f"{vllm_url}/models", vllm_log).json()["data"]
            if not any(model["id"] == model_id for model in models):
                raise RuntimeError(f"vLLM không phục vụ model {model_id}.")
            if not standalone:
                timing["phase"] = "backend_startup"
                backend = processes.enter_context(local_process(
                    [str(backend_python), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
                    backend_log, env,
                ))
                token = wait_http(backend, f"{base_url}/api/token", backend_log, method="POST",
                                  headers={"X-API-KEY": api_key}).json()["access_token"]
                session.headers["Authorization"] = f"Bearer {token}"
        finally:
            memory["_window"] = (started, time.perf_counter())
    memory.pop("_vram_raw")
    return time.perf_counter() - started, memory


def warmup_stats(records):
    valid = [r for r in records if r["vram_status"] == "ok"]
    if not valid:
        return {}
    result = {"warmup_vram_samples": sum(r["vram_samples"] for r in valid),
              "warmup_total_peak_mib": max(r["total_peak_mib"] for r in valid)}
    for gpu in range(len(gpu_handles)):
        prefix = f"gpu{gpu}_"
        result[f"warmup_{prefix}peak_mib"] = max(r[f"{prefix}peak_mib"] for r in valid)
        result[f"warmup_{prefix}min_free_mib"] = min(r[f"{prefix}min_free_mib"] for r in valid)
        if valid[0]["trial"] == 1:
            ready = valid[0][f"{prefix}ready_mib"]
            result[f"warmup_{prefix}ready_mib"] = ready
            result[f"warmup_{prefix}extra_mib"] = max(0, result[f"warmup_{prefix}peak_mib"] - ready)
    return result


def benchmark_candidate(case, model_id, batch_size=None):
    standalone = batch_size is None
    size = 1 if standalone else batch_size
    mode = "qwen_only" if standalone else "pipeline"
    folder = run_dir / case / (mode if standalone else f"batch_{size:02}")
    folder.mkdir(parents=True, exist_ok=False)
    identity = {"case": case, "model_id": model_id, "revision": revisions[model_id],
                "quantization": "GPTQ 4-bit", "mode": mode, "batch_size_requested": size}
    vllm_log, backend_log = folder / "vllm.log", folder / "backend.log"
    env = candidate_env(folder, model_id, size)
    logs = (vllm_log, backend_log)
    rows = qwen_rows if standalone else pipeline_rows
    measured, warmup = [], []
    timing, startup, startup_memory = {"phase": "vllm_startup"}, None, {}
    try:
        timing["phase"] = "preflight"
        ensure_idle_gpus()
        recheck_ports()
        timing["phase"] = "vllm_startup"
        with ExitStack() as processes, requests.Session() as session:
            session.trust_env = False
            startup, startup_memory = launch_candidate(
                processes, session, env, model_id, standalone, vllm_log, backend_log, timing
            )
            for phase, count in (("warmup", WARMUP_RUNS), ("measured", QWEN_VRAM_REPEATS if standalone else REPEATS)):
                timing["phase"] = phase
                if phase == "measured":
                    save_vllm_metrics(session, folder, "after_warmup")
                for trial in range(1, count + 1):
                    observation = qwen_only_request(session, model_id) if standalone else pipeline_request(session, size)
                    row = record_trial(identity, phase, trial, *observation, logs, rows)
                    (measured if phase == "measured" else warmup).append(row)
                    save_outputs()
                    print(f"  {phase} {trial}/{count}: {row['status']} {row['latency_seconds']:.3f}s, VRAM {row['vram_status']}", flush=True)
                    if row["status"] != "ok":
                        raise observation[-1]
            save_vllm_metrics(session, folder, "after_measured")
    except Exception as error:
        phase = timing["phase"]
        status, details = error_status(error, logs, phase), str(error)
        print(f"{case} {mode} batch {size}: {status} ({phase}): {details}", flush=True)
        print(f"Log: {folder}", flush=True)
    else:
        status, details = "ok", ""
    if standalone:
        table46.append(summarize_qwen_only(identity, status, measured, details))
    else:
        summary = summarize_pipeline(identity, status, phase, startup, folder, details, measured)
        summary.update({f"startup_{key}": value for key, value in startup_memory.items()})
        summary.update(warmup_stats(warmup))
        summary_rows.append(summary)
    save_outputs()
    return status


try:
    save_outputs()
    for case, model_id in MODEL_CASES:
        print(f"{case}: VRAM Qwen riêng trên truy vấn {qwen_probe_id}", flush=True)
        benchmark_candidate(case, model_id)
        for size in BATCH_SIZES:
            print(f"{case}: toàn pipeline, batch {size}", flush=True)
            benchmark_candidate(case, model_id, size)
finally:
    nvml.nvmlShutdown()

print(pd.DataFrame(summary_rows).round(3))
print(pd.DataFrame(table46).round(3))
print(pd.DataFrame(table47).round(4))
print(pd.DataFrame(table48).round(4))
print(f"Kết quả, CSV và nhật ký: {run_dir}")


from collections import Counter
from csv import DictReader
from math import ceil, isclose
from statistics import mean, median


def verify_benchmark_exports(folder, cases, sizes, repeats, qwen_repeats):
    def read(name):
        with (folder / name).open(encoding="utf-8-sig", newline="") as handle:
            return list(DictReader(handle))

    def equal_number(row, field, expected):
        if not isclose(float(row[field]), expected, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{field}: CSV={row[field]}, tính lại={expected}")

    inputs = {
        "pipeline": "pipeline_batch_trials.csv",
        "summary": "pipeline_batch_summary.csv",
        "qwen": "qwen_only_trials.csv",
        "telemetry": "qwen_query_telemetry.csv",
        "b46": "table_4_6_qwen_vram.csv",
        "b47": "table_4_7_stage_timing.csv",
        "b48": "table_4_8_pipeline_latency.csv",
    }
    try:
        data = {key: read(name) for key, name in inputs.items()}
    except (OSError, UnicodeError, ValueError) as error:
        return [f"Không đọc được CSV: {error}"], {}

    errors = []
    checks = {}
    for case, model_id in cases:
        try:
            [vram] = [r for r in data["b46"] if r["case"] == case]
            qwen = [r for r in data["qwen"] if r["case"] == case and r["phase"] == "measured"]
            if (vram["status"] != "ok" or len(qwen) != qwen_repeats
                    or {r["trial"] for r in qwen} != {str(i) for i in range(1, qwen_repeats + 1)}):
                raise ValueError(f"VRAM riêng Qwen: trạng thái {vram['status']}, {len(qwen)}/{qwen_repeats} lượt.")
            if any(r["status"] != "ok" or r["vram_status"] != "ok" or r["model_id"] != model_id for r in qwen):
                raise ValueError("Có lượt Qwen riêng thiếu VRAM hoặc chạy sai model.")
            peak = max(qwen, key=lambda r: float(r["gpu0_peak_mib"]))
            if float(peak["trial"]) != float(vram["peak_trial"]):
                raise ValueError("Mốc trước suy luận và đỉnh VRAM không được ghép theo cùng lượt.")
            before, maximum = float(peak["gpu0_ready_mib"]), float(peak["gpu0_peak_mib"])
            equal_number(vram, "infer_vram_ready_mib", before)
            equal_number(vram, "infer_vram_peak_mib", maximum)
            equal_number(vram, "infer_vram_extra_mib", max(0, maximum - before))
            checks[f"{case}/qwen_only"] = {"measured_trials": len(qwen)}
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"{case}/qwen_only: {error}")

        for size in sizes:
            label = f"{case}/batch_{size}"
            try:
                [summary] = [r for r in data["summary"] if r["case"] == case and r["batch_size_requested"] == str(size)]
                if summary["status"] != "ok":
                    raise ValueError(f"{summary['status']} ({summary['phase']}), log: {summary['logs']}")
                selected = [r for r in data["pipeline"] if r["case"] == case and r["phase"] == "measured"
                            and r["batch_size_requested"] == str(size)]
                expected_trials = {str(i) for i in range(1, repeats + 1)}
                if len(selected) != repeats or {r["trial"] for r in selected} != expected_trials:
                    raise ValueError(f"Có {len(selected)} dòng đo, cần đủ {repeats} lượt riêng biệt.")
                if any(r["status"] != "ok" or r["vram_status"] != "ok" or r["model_id"] != model_id
                       or float(r["batch_size_actual"]) != size for r in selected):
                    raise ValueError("Có lượt lỗi, thiếu mẫu VRAM, sai model hoặc sai batch xử lý.")
                traces = Counter(r["trial"] for r in data["telemetry"] if r["case"] == case and r["mode"] == "pipeline"
                                 and r["phase"] == "measured" and r["batch_size_requested"] == str(size)
                                 and r["request_status"] == "ok")
                if traces != Counter({trial: size for trial in expected_trials}):
                    raise ValueError("Số dòng telemetry theo truy vấn không khớp số lượt và kích thước batch.")

                stages = [r for r in data["b47"] if r["case"] == case and r["batch_size_actual"] == str(size)]
                stage_names = set(TABLE_47_STAGES)
                if len(stages) != len(stage_names) or {r["stage"] for r in stages} != stage_names:
                    raise ValueError("Bảng 4.7 thiếu hoặc trùng thành phần.")
                for row in stages:
                    seconds = [float(r[f"server_{row['stage']}_ms"]) / 1000 for r in selected]
                    for field, value in (("median_seconds", median(seconds)), ("mean_seconds", mean(seconds)),
                                         ("min_seconds", min(seconds)), ("max_seconds", max(seconds))):
                        equal_number(row, field, value)
                [end_to_end] = [r for r in data["b48"] if r["case"] == case and r["batch_size_actual"] == str(size)]
                latency = sorted(float(r["latency_seconds"]) for r in selected)
                equal_number(end_to_end, "successful_trials", repeats)
                equal_number(end_to_end, "median_seconds", median(latency))
                equal_number(end_to_end, "p95_seconds", latency[ceil(0.95 * repeats) - 1])
                equal_number(end_to_end, "queries_per_second", repeats * size / sum(latency))
                equal_number(end_to_end, "qwen_api_branch_median_seconds",
                             median(float(r["server_mcot_ms"]) for r in selected) / 1000)
                checks[label] = {"measured_trials": len(selected), "qwen_traces": sum(traces.values())}
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
                errors.append(f"{label}: {error}")
    return errors, checks


validation_errors, validation_checks = verify_benchmark_exports(
    run_dir, MODEL_CASES, BATCH_SIZES, REPEATS, QWEN_VRAM_REPEATS,
)
validation_report = run_dir / "validation_report.json"
write_json(validation_report, {
    "status": "ok" if not validation_errors else "incomplete",
    "checks": validation_checks,
    "errors": validation_errors,
})
print(f"Xác nhận kết quả: {validation_report}")
if validation_errors:
    raise RuntimeError("Benchmark chưa xuất đủ kết quả hợp lệ.\n" + "\n".join(validation_errors))
print("Đã xác nhận đủ dữ liệu và tính lại thành công các chỉ số chính của Bảng 4.6, 4.7 và 4.8.")
