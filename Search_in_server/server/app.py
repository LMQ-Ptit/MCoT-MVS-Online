"""FastAPI backend for FashionIQ on a single NVIDIA GPU."""

import hmac
import json
import logging
import os
import sys
from contextvars import ContextVar
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

import jwt
import torch
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from PIL import Image

REPO_DIR = Path(__file__).resolve().parents[1]
for path in (REPO_DIR, REPO_DIR / "src", REPO_DIR / "segment"):
    sys.path.insert(0, str(path))

from vllm_extractor import COT_SYSTEM_PROMPT, COT_USER_PROMPT_TEMPLATE, DEFAULT_VLLM_MODEL, MCoTExtractor

DATA_DIR = Path(os.environ.get("MCOT_DATA_DIR", Path.home() / "mcot-data"))
DEFAULT_GALLERY = DATA_DIR / "mcot-vectors-toptee/gallery_toptee_vectors.runtime.pt"
DEFAULT_CHECKPOINT = DATA_DIR / "mcot-mvs-weights-full/toptee.pt"
TOKEN_TTL = 3600
MAX_BATCH_ITEMS = int(os.environ.get("MCOT_BENCHMARK_MAX_ITEMS", "16"))
JWT_ALG = "HS256"
gpu_lock = Lock()
trace_lock = Lock()
logger = logging.getLogger(__name__)

# One trace per executor task. The extractor and OpenAI client retain their normal request path.
BENCHMARK = os.environ.get("MCOT_BENCHMARK") == "1"
current_qwen_call = ContextVar("current_qwen_call")
QWEN_MAX_TOKENS = int(os.environ.get("MCOT_BENCHMARK_MAX_TOKENS", "256"))
QWEN_TEMPERATURE = float(os.environ.get("MCOT_BENCHMARK_TEMPERATURE", "0.2"))
QWEN_SEED = int(os.environ.get("MCOT_BENCHMARK_SEED", "0"))


def measure_chat_completion(create):
    def traced_create(**kwargs):
        kwargs.update(max_tokens=QWEN_MAX_TOKENS, temperature=QWEN_TEMPERATURE, seed=QWEN_SEED)
        telemetry = current_qwen_call.get()
        if telemetry:
            raise RuntimeError("Expected exactly one vLLM request per query.")
        api_started = perf_counter()
        response = create(**kwargs)
        api_finished = perf_counter()
        usage = response.usage
        if usage is None or len(response.choices) != 1:
            raise RuntimeError("vLLM did not return usage and one completion.")
        choice = response.choices[0]
        details = getattr(usage, "prompt_tokens_details", None)
        telemetry.update({
            "api_ms": (api_finished - api_started) * 1000,
            "api_started_at": api_started,
            "api_finished_at": api_finished,
            "vllm_request_id": response.id,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "finish_reason": choice.finish_reason,
            "stop_reason": getattr(choice, "stop_reason", None),
            "cached_prompt_tokens": getattr(details, "cached_tokens", None),
            "content": choice.message.content,
        })
        return response
    return traced_create


def strict_output_ok(content):
    if not isinstance(content, str):
        return False
    decoder = json.JSONDecoder()
    for index, char in enumerate(content):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(content, index)
        except ValueError:
            continue
        if isinstance(value, dict) and all(
            isinstance(value.get(key), str) and value[key].strip()
            for key in ("target", "retained", "deleted")
        ):
            return True
    return False


def qwen_probe_messages(image_path, text):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    encoded = MCoTExtractor._encode_image_to_base64(image)
    return [
        {"role": "system", "content": COT_SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
            {"type": "text", "text": COT_USER_PROMPT_TEMPLATE.replace("{modification_text}", text)},
        ]},
    ]


def load_mcot():
    model_name = os.environ.get("MCOT_MODEL_NAME", DEFAULT_VLLM_MODEL)
    api_base = os.environ.get("MCOT_VLLM_BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
    api_key = os.environ.get("MCOT_VLLM_API_KEY", "EMPTY")
    request = Request(f"{api_base}/models", headers={"Authorization": f"Bearer {api_key}"})
    open_models = urlopen
    if urlsplit(api_base).hostname in {"localhost", "127.0.0.1", "::1"}:
        open_models = build_opener(ProxyHandler({})).open
    try:
        with open_models(request, timeout=5) as response:
            models = json.load(response)["data"]
    except (URLError, TimeoutError, ValueError, KeyError) as exc:
        raise RuntimeError(f"Cannot read models at {api_base}. Start vLLM before FastAPI.") from exc
    if not any(model["id"] == model_name for model in models):
        raise RuntimeError(f"The API at {api_base} does not serve {model_name}.")
    extractor = MCoTExtractor(mode="api", model_name=model_name, device="cpu", api_base=api_base, api_key=api_key)
    if extractor.client is None:
        raise RuntimeError("Install the backend dependencies with server/setup.sh.")
    extractor.client = extractor.client.with_options(timeout=150.0, max_retries=0)
    completions = extractor.client.chat.completions
    if BENCHMARK:
        completions.create = measure_chat_completion(completions.create)
    return extractor


def load_cir(checkpoint_path):
    from model import CIRModel

    cir = CIRModel(pretrained=None)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("CIRModel") or checkpoint.get("state_dict") or checkpoint.get("model") or checkpoint
    cir.load_state_dict(weights, strict=True, assign=True)
    del weights, checkpoint
    return cir.to(device="cuda:0", dtype=torch.float32).eval()



@asynccontextmanager
async def lifespan(app):
    app.state.api_key = os.environ.get("MCOT_SEARCH_API_KEY") or os.environ.get("API_KEY")
    app.state.jwt_secret = os.environ.get("MCOT_SEARCH_JWT_SECRET") or os.environ.get("JWT_SECRET")
    if not app.state.api_key or not app.state.jwt_secret:
        raise RuntimeError("Set MCOT_SEARCH_API_KEY and MCOT_SEARCH_JWT_SECRET before starting FastAPI.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one NVIDIA GPU with CUDA_VISIBLE_DEVICES.")

    gallery_path = Path(os.environ.get("MCOT_GALLERY_PATH", DEFAULT_GALLERY))
    checkpoint_path = Path(os.environ.get("MCOT_CIR_CHECKPOINT", DEFAULT_CHECKPOINT))
    for path in (gallery_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required backend artifact is missing: {path}")

    print("[startup] Checking vLLM", flush=True)
    app.state.mcot = load_mcot()
    print("[startup] Loading Segment on GPU 0", flush=True)
    from get_masks import load_segment_pipeline

    with torch.cuda.device(0):
        app.state.seg = load_segment_pipeline(device="cuda:0", load_clip=True, visual_only=True,
                                              ram_pretrained=os.environ.get("MCOT_RAM_CHECKPOINT"),
                                              sam_weights=os.environ.get("MCOT_SAM_CHECKPOINT"))
    print("[startup] Loading CIR on GPU 0", flush=True)
    app.state.cir = load_cir(checkpoint_path)
    print(f"[startup] Loading gallery {gallery_path.name}", flush=True)
    gallery = torch.load(gallery_path, map_location="cpu", weights_only=gallery_path.name == "gallery_toptee_vectors.runtime.pt")
    app.state.gallery_features = gallery["features"].float()
    app.state.gallery_ids = gallery["ids"]
    if len(app.state.gallery_ids) == 0 or len(app.state.gallery_features) != len(app.state.gallery_ids):
        raise RuntimeError("Gallery features and IDs must have the same nonzero length.")
    app.state.batch_size = int(os.environ.get("MCOT_BATCH_SIZE", "2"))
    app.state.benchmark_traces = {}
    with ThreadPoolExecutor(max_workers=app.state.batch_size) as executor:
        app.state.mcot_executor = executor
        print("READY: models + gallery loaded (MCoT mode=api, branches=parallel)", flush=True)
        yield


app = FastAPI(title="MCoT Search API", lifespan=lifespan)


def verify_token(authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing Bearer token")
    try:
        jwt.decode(authorization[7:], app.state.jwt_secret, algorithms=[JWT_ALG])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid token")


@app.post("/api/token")
def get_token(x_api_key: str = Header(None)):
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), app.state.api_key.encode()):
        raise HTTPException(401, "Invalid API key")
    now = datetime.now(timezone.utc)
    token = jwt.encode(
        {"sub": "manh", "iat": now, "exp": now + timedelta(seconds=TOKEN_TTL)},
        app.state.jwt_secret,
        algorithm=JWT_ALG,
    )
    return {"access_token": token, "token_type": "bearer", "expires_in": TOKEN_TTL}


def run_mcot(extractor, image, text):
    telemetry = {}
    token = current_qwen_call.set(telemetry)
    started = perf_counter()
    try:
        result = extractor.extract(image, text)
        finished = perf_counter()
    except Exception as exc:
        logger.exception("MCoT inference endpoint failed")
        raise HTTPException(502, "MCoT inference endpoint failed") from exc
    finally:
        current_qwen_call.reset(token)
    if not BENCHMARK:
        return result, (finished - started) * 1000, {}
    if not telemetry:
        raise RuntimeError("The extractor did not call the instrumented vLLM API.")
    telemetry["extract_ms"] = (finished - started) * 1000
    telemetry["before_api_ms"] = (telemetry.pop("api_started_at") - started) * 1000
    telemetry["after_api_ms"] = (finished - telemetry.pop("api_finished_at")) * 1000
    telemetry["raw_json_ok"] = strict_output_ok(telemetry.pop("content"))
    return result, telemetry["extract_ms"], telemetry


def read_image(upload):
    try:
        with Image.open(upload.file) as source:
            return source.convert("RGB")
    except (OSError, ValueError) as exc:
        raise HTTPException(400, "Invalid image file") from exc


def segment_features(pipeline, images):
    if len(images) == 1:
        return [pipeline.process_image(
            images[0], is_draw=False, compute_clip_features=True,
        )["seg_features"]]

    tags = pipeline.ram.get_batch_tags(images)
    prompts = [". ".join(labels) + "." if labels else "clothing." for labels in tags]
    groundings = pipeline.dino.get_batch_groundings(prompts, images)
    boxes = [item["boxes"].cpu().numpy() for item in groundings]
    # The existing SAM predictor owns mutable state and processes each image in turn.
    masks, _, _ = pipeline.sam.get_batch_masks(boxes, images)
    return [pipeline.pool_mask_features(image, mask)
            for image, mask in zip(images, masks, strict=True)]


def search_batch(texts, uploads, top_k):
    started = perf_counter()
    images = [read_image(upload) for upload in uploads]
    state = app.state

    lock_started = perf_counter()
    with gpu_lock, torch.inference_mode():
        lock_ms = (perf_counter() - lock_started) * 1000
        branches_started = perf_counter()
        futures = []
        try:
            for image, text in zip(images, texts, strict=True):
                futures.append(state.mcot_executor.submit(run_mcot, state.mcot, image.copy(), text))
            segment_started = perf_counter()
            with torch.cuda.device(0):
                features = segment_features(state.seg, images)
                torch.cuda.synchronize(0)
            segment_ms = (perf_counter() - segment_started) * 1000
            mcot_outputs, mcot_times, qwen_traces = zip(*(future.result() for future in futures))
        finally:
            # Drain work from this batch before another request takes the GPU lock.
            for future in futures:
                future.cancel()
            wait(futures)
        branches_ms = (perf_counter() - branches_started) * 1000

        cir_started = perf_counter()
        with torch.cuda.device(0):
            queries = state.cir.extract_query(
                modified_text=texts,
                reference_image=images,
                reference_seg_feature_list=[feature.to("cuda:0") for feature in features],
                llm_info_dict={field: [item[field] for item in mcot_outputs]
                               for field in ("target", "retained", "deleted")},
            ).float().cpu()
        cir_ms = (perf_counter() - cir_started) * 1000

    rank_started = perf_counter()
    ids = state.gallery_ids
    top_k = max(1, min(top_k, 50, len(ids)))
    scores, indices = torch.topk(queries @ state.gallery_features.T, top_k, dim=1)
    results = [
        {"query_text": text, "results": [
            {"rank": rank, "image_id": str(ids[int(index)]), "score": round(float(score), 4)}
            for rank, (score, index) in enumerate(zip(row_scores, row_indices), start=1)
        ]}
        for text, row_scores, row_indices in zip(texts, scores, indices, strict=True)
    ]
    finished = perf_counter()
    rank_ms = (finished - rank_started) * 1000
    total_ms = (finished - started) * 1000
    mcot_ms = max(mcot_times)
    return results, {
        "lock_wait": lock_ms, "segment": segment_ms, "mcot": mcot_ms,
        "branches": branches_ms, "cir": cir_ms, "rank": rank_ms, "total": total_ms,
    }, qwen_traces


def set_server_timing(response, timings):
    response.headers["Server-Timing"] = ", ".join(
        f"{name};dur={duration:.6f}" for name, duration in timings.items()
    )


@app.post("/api/list", dependencies=[Depends(verify_token)])
def list_results(
    response: Response,
    text: str = Form(...),
    image: UploadFile = File(...),
    top_k: int = Form(10),
):
    results, timings, _ = search_batch([text], [image], top_k)
    set_server_timing(response, timings)
    return results[0]


@app.post("/api/list/batch", dependencies=[Depends(verify_token)])
def list_batch_results(
    response: Response,
    texts: list[str] = Form(...),
    images: list[UploadFile] = File(...),
    top_k: int = Form(10),
    batch_size: int | None = Form(None),
):
    started = perf_counter()
    count = len(images)
    if len(texts) != count:
        raise HTTPException(422, "Provide one text for each image, in the same order")
    if not 1 <= count <= MAX_BATCH_ITEMS:
        raise HTTPException(422, f"Provide 1 to {MAX_BATCH_ITEMS} items per request")
    limit = app.state.batch_size
    if batch_size is None:
        batch_size = limit
    if batch_size < 1 or (BENCHMARK and batch_size > limit):
        raise HTTPException(422, f"batch_size must be between 1 and {limit}")
    processing_size = min(batch_size, limit, count)
    results, timings, traces = [], {}, []
    for start in range(0, count, processing_size):
        stop = start + processing_size
        group_results, group_timings, group_traces = search_batch(texts[start:stop], images[start:stop], top_k)
        results.extend(group_results)
        traces.extend(group_traces)
        for name, duration in group_timings.items():
            timings[name] = timings.get(name, 0.0) + duration
    timings["total"] = (perf_counter() - started) * 1000
    set_server_timing(response, timings)
    if not BENCHMARK:
        return {"batch_size": count, "processing_batch_size": processing_size, "results": results}
    trace_id = uuid4().hex
    with trace_lock:
        traces_by_id = app.state.benchmark_traces
        if len(traces_by_id) >= 32:
            traces_by_id.pop(next(iter(traces_by_id)))
        traces_by_id[trace_id] = traces
    response.headers["X-Benchmark-Trace"] = trace_id
    return {"batch_size": count, "processing_batch_size": processing_size, "results": results}


@app.get("/benchmark/trace/{trace_id}", dependencies=[Depends(verify_token)])
def get_trace(trace_id: str):
    with trace_lock:
        traces = app.state.benchmark_traces.pop(trace_id, None)
    if traces is None:
        raise HTTPException(404, "Missing benchmark trace")
    return traces


if __name__ == "__main__":
    print(json.dumps(qwen_probe_messages(sys.argv[1], sys.argv[2]), ensure_ascii=True))
