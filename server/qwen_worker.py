import json
import sys
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vllm_extractor import COT_SYSTEM_PROMPT, COT_USER_PROMPT_TEMPLATE


def parse_model_response(raw_text):
    decoder = json.JSONDecoder()
    keys = ("target", "retained", "deleted")
    for index, char in enumerate(raw_text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(raw_text, index)
        except ValueError:
            continue
        if isinstance(obj, dict) and all(isinstance(obj.get(key), str) and obj[key].strip() for key in keys):
            return {key: obj[key] for key in keys}
    return None


def vllm_infer(spec):
    from vllm import LLM, SamplingParams

    quantization = "bitsandbytes" if spec["quantization"] == "nf4" else spec["quantization"]
    load_format = "bitsandbytes" if quantization == "bitsandbytes" else "safetensors"
    print(f'Loading {spec["model_id"]} with quantization={quantization}, format={load_format}', flush=True)
    engine = LLM(
        model=spec["model_path"], quantization=quantization, load_format=load_format, dtype="half",
        tensor_parallel_size=spec["gpus"], distributed_executor_backend="mp" if spec["gpus"] > 1 else None,
        enforce_eager=True, max_model_len=spec["max_model_len"], max_num_seqs=1,
        gpu_memory_utilization=spec["gpu_memory_utilization"],
        block_size=spec["kv_cache_block_size"], num_gpu_blocks_override=spec["kv_cache_blocks"],
        kv_cache_dtype="auto",
        enable_prefix_caching=False, mm_processor_cache_gb=0,
        limit_mm_per_prompt={"image": 1, "video": 0}, mm_processor_kwargs={"max_pixels": 512 * 512},
        generation_config="vllm", seed=0,
    )
    params = SamplingParams(temperature=0.0, max_tokens=spec["max_tokens"])
    def infer(request):
        result = engine.generate([request], sampling_params=params, use_tqdm=False)[0]
        output = result.outputs[0]
        return {"text": output.text, "input_tokens": len(result.prompt_token_ids),
                "output_tokens": len(output.token_ids), "finish_reason": output.finish_reason}

    return infer, engine


def worker_memory_stats(worker):
    # vLLM V0, pinned to 0.10.2. The loader records the GPU allocation delta.
    return {
        "rank": worker.rank,
        "weights_bytes": worker.model_runner.model_memory_usage,
        "kv_cache_block_bytes": worker.get_cache_block_size_bytes(),
        "kv_cache_blocks": worker.cache_engine[0].num_gpu_blocks,
    }


def profile_vllm_memory(engine, expected_ranks, expected_blocks):
    try:
        stats = engine.collective_rpc(worker_memory_stats)
        if len(stats) != expected_ranks or sorted(item["rank"] for item in stats) != list(range(expected_ranks)):
            raise ValueError("Kết quả đo vLLM chưa đủ GPU đang chạy mô hình.")
        if any(item["kv_cache_blocks"] != expected_blocks for item in stats):
            raise ValueError("Số block KV cache thực tế khác cấu hình yêu cầu.")
        mib = 1024 ** 2
        return {
            "model_weights_mib": round(sum(item["weights_bytes"] for item in stats) / mib, 2),
            "kv_cache_total_mib": round(sum(
                item["kv_cache_blocks"] * item["kv_cache_block_bytes"] for item in stats
            ) / mib, 2),
            "kv_cache_blocks_actual": expected_blocks,
            "vllm_memory_by_rank": stats,
        }
    except Exception as error:
        # Optional telemetry must not discard a successful inference run.
        print(f"Không đọc được telemetry VRAM vLLM: {error}", flush=True)
        return {"vllm_memory_error": str(error)}


def profile_single_inference(infer, gpu_ids):
    """Sample device memory while generating exactly one warmed-up request."""
    import pynvml as nvml

    initialized = False
    try:
        nvml.nvmlInit()
        initialized = True
        handles = [nvml.nvmlDeviceGetHandleByIndex(int(gpu)) for gpu in gpu_ids]

        def read():
            return [nvml.nvmlDeviceGetMemoryInfo(handle).used for handle in handles]

        stop = Event()
        samples, errors = [], []
        ready = read()

        def poll():
            while not stop.is_set():
                try:
                    started = perf_counter()
                    readings = read()
                    samples.append((started, perf_counter(), readings))
                except nvml.NVMLError as error:
                    errors.append(str(error))
                    break
                stop.wait(0.02)

        sampler = Thread(target=poll, name="inference-vram-sampler", daemon=True)
        sampler.start()
        try:
            started = perf_counter()
            output = infer()
            ended = perf_counter()
        finally:
            stop.set()
            sampler.join()

        inside = [readings for start, end, readings in samples if started <= start <= end <= ended]
        if errors or len(inside) < 2:
            return {
                "infer_vram_samples": len(inside),
                "infer_vram_error": errors[0] if errors else "Fewer than two complete NVML samples during inference.",
            }
        mib = 1024 ** 2
        peak = max(map(sum, inside))
        per_gpu = {
            gpu: max(sample[i] for sample in inside) / mib
            for i, gpu in enumerate(gpu_ids)
        }
        return {
            "infer_vram_ready_mib": sum(ready) / mib,
            "infer_vram_peak_mib": peak / mib,
            "infer_vram_extra_mib": max(0, peak - sum(ready)) / mib,
            "infer_vram_peak_by_gpu_mib": per_gpu,
            "infer_vram_samples": len(inside),
            "infer_vram_output_tokens": output["output_tokens"],
        }
    except nvml.NVMLError as error:
        return {"infer_vram_error": str(error)}
    finally:
        if initialized:
            nvml.nvmlShutdown()


def main():
    config, output_path = map(Path, sys.argv[1:])
    spec = json.loads(config.read_text(encoding="utf-8"))
    if torch.cuda.device_count() < spec["gpus"]:
        raise RuntimeError(f'Need {spec["gpus"]} visible CUDA GPUs.')
    expected_uuids = spec.get("gpu_uuids")
    if expected_uuids is not None:
        actual_uuids = [f"GPU-{torch.cuda.get_device_properties(i).uuid}" for i in range(spec["gpus"])]
        if actual_uuids != expected_uuids:
            raise RuntimeError(f"CUDA devices {actual_uuids} differ from NVML devices {expected_uuids}.")
    print(f'Resolving model files for {spec["model_id"]}', flush=True)
    started = perf_counter()
    model_path = snapshot_download(
        spec["model_id"],
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.tiktoken", "*.jinja"],
    )
    snapshot_seconds = perf_counter() - started
    spec["model_path"] = model_path
    started = perf_counter()
    processor = AutoProcessor.from_pretrained(model_path, max_pixels=512 * 512)
    infer, engine = vllm_infer(spec)
    load_seconds = perf_counter() - started
    vllm_memory = profile_vllm_memory(engine, spec["gpus"], spec["kv_cache_blocks"])

    requests = {}
    for query in spec["queries"]:
        with Image.open(config.parent / query["prepared_image"]) as source:
            image = source.convert("RGB")
        messages = [
            {"role": "system", "content": COT_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": COT_USER_PROMPT_TEMPLATE.replace("{modification_text}", query["query_text"])},
            ]},
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        requests[query["query_id"]] = {"prompt": prompt, "multi_modal_data": {"image": image}}

    first_query_id = next(iter(requests))
    first_request = requests[first_query_id]
    for index in range(spec["warmup_runs"]):
        for request in requests.values():
            infer(request)
        print(f"Warm-up {index + 1}: {len(requests)} queries", flush=True)

    samples = []
    for trial in range(1, spec["repeats"] + 1):
        for query_id, request in requests.items():
            started = perf_counter()
            result = infer(request)
            elapsed = perf_counter() - started
            parsed = parse_model_response(result["text"])
            samples.append({
                "query_id": query_id, "trial": trial, "seconds": elapsed, **result,
                "parsed_response": parsed, "parse_status": "ok" if parsed is not None else "invalid_json_or_fields",
            })
            print(f"{query_id} | run {trial}: {elapsed:.3f}s | {result['output_tokens']} tokens", flush=True)

    vram_trials = []
    vram_repeats = spec.get("vram_repeats", 0)
    vram_requests = requests if vram_repeats else {first_query_id: first_request}
    for trial in range(1, (vram_repeats or 1) + 1):
        for query_id, request in vram_requests.items():
            print(f"{query_id} | VRAM run {trial}", flush=True)
            measurement = profile_single_inference(lambda: infer(request), spec["gpu_ids"])
            vram_trials.append({"infer_vram_query_id": query_id, "trial": trial, **measurement})
    output_path.write_text(json.dumps({
        "model_revision": Path(model_path).name, "snapshot_seconds": snapshot_seconds,
        "load_seconds": load_seconds, "samples": samples, "vllm_memory": vllm_memory,
        "single_inference_vram": {key: value for key, value in vram_trials[0].items() if key != "trial"},
        "vram_trials": vram_trials if vram_repeats else [],
    }, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
