from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


FIQ_DIR = Path(__file__).resolve().parents[1] / "data" / "fiq"
CATEGORIES = ("dress", "shirt", "toptee")
REASONING_FIELDS = ("ModifiedImageCaption", "Retained", "Removed")


def find_checkpoint(weights_dir, category):
    if not weights_dir.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {weights_dir}")
    matches = sorted(path for path in weights_dir.rglob(f"{category}.pt") if path.is_file())
    if len(matches) != 1:
        found = ", ".join(map(str, matches)) or "none"
        raise ValueError(f"Expected one {category}.pt under {weights_dir}, found {found}. Use --model-path to select a file.")
    return matches[0]


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def audit_data(category, dataset_dir, image_dir, seg_dir, *, live=False):
    query_file = (dataset_dir / "captions" / f"cap.{category}.val.json" if live
                  else FIQ_DIR / "llm_data" / f"cap_llm.{category}.val.json")
    queries = read_json(query_file)
    gallery = read_json(dataset_dir / "image_splits" / f"split.{category}.val.json")
    if not live:
        keywords = read_json(dataset_dir / f"keywords_in_mods_{category}.json")
        read_json(dataset_dir / f"correction_dict_{category}.json")
    if not queries or not gallery or len(set(gallery)) != len(gallery):
        raise ValueError("Expected a nonempty validation split with unique gallery IDs.")

    references, targets = set(), set()
    for index, query in enumerate(queries):
        reference, target = query.get("candidate"), query.get("target")
        captions = query.get("captions")
        if not all(isinstance(name, str) and name for name in (reference, target)):
            raise ValueError(f"Query {index} is missing a reference or target ID.")
        if not isinstance(captions, list) or len(captions) != 2 or not all(isinstance(c, str) for c in captions):
            raise ValueError(f"Query {index} must contain two modification captions.")
        if not live and any(not isinstance(query.get(field), str) for field in REASONING_FIELDS):
            raise ValueError(f"Query {index} is missing a reasoning field: {REASONING_FIELDS}.")
        if not live and not keywords.get(f"{reference}_{target}"):
            raise ValueError(f"Query {index} is missing the keywords used by the reference-image overlay.")
        references.add(reference)
        targets.add(target)

    query_gallery = references | targets
    outside_gallery = targets - set(gallery)
    if outside_gallery:
        raise ValueError(f"{len(outside_gallery)} target IDs are outside the gallery: {sorted(outside_gallery)[:5]}")

    missing_segments = [] if live else sorted(
        name for name in references if not (seg_dir / name / "seg_feature.pt").is_file()
    )
    missing_images = sorted(name for name in query_gallery | set(gallery)
                            if live or not (image_dir / f"{name}.png").is_file())
    summary = {
        "category": category,
        "split": "val",
        "num_queries": len(queries),
        "num_reference_images": len(references),
        "query_gallery_size": len(query_gallery),
        "split_gallery_size": len(gallery),
        "missing_region_features": len(missing_segments),
        "reasoning_source": "vllm" if live else "precomputed",
    }
    if not live:
        summary.update(missing_resized_images=len(missing_images), image_dir=str(image_dir),
                       seg_feature_dir=str(seg_dir))
    return summary, missing_images, missing_segments, queries, gallery


def find_raw_images(raw_dir, missing_images):
    if not raw_dir.is_dir():
        raise ValueError(f"Raw image directory does not exist: {raw_dir}")
    wanted = set(missing_images)
    raw_images = {}
    for image in raw_dir.rglob("*"):
        if image.stem not in wanted or image.suffix.lower() not in (".png", ".jpg", ".jpeg") or not image.is_file():
            continue
        if image.stem in raw_images:
            raise ValueError(f"Multiple original images for {image.stem} in {raw_dir}. Select a narrower --raw-image-dir.")
        raw_images[image.stem] = image
    return raw_images


def prepare_missing_images(raw_images, image_dir):
    from PIL import Image

    image_dir.mkdir(parents=True, exist_ok=True)
    for name, source in raw_images.items():
        destination = image_dir / f"{name}.png"
        with NamedTemporaryFile(dir=image_dir, suffix=".png.part", delete=False) as file:
            temporary = Path(file.name)
        try:
            with Image.open(source) as image:
                image.resize((256, 256), Image.Resampling.LANCZOS).save(temporary, format="PNG")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def load_checkpoint(checkpoint):
    import torch

    if not torch.cuda.is_available():
        raise ValueError("CUDA is required to evaluate the checkpoint. Use --check-only for the data audit.")

    from model import CIRModel

    model = CIRModel(pretrained=None)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["CIRModel"], strict=True)
    del weights
    return model.cuda().float().eval()


def validate_checkpoint(args, checkpoint, image_dir, seg_dir):
    import torch
    from validate import fashioniq_val_retrieval

    model = load_checkpoint(checkpoint)
    with torch.no_grad():
        return fashioniq_val_retrieval(
            args.dress_type, model, str(FIQ_DIR / "fashionIQ_dataset"),
            image_dir=image_dir, seg_feature_dir=seg_dir, llm_data_dir=FIQ_DIR / "llm_data", strict=True,
            batch_size=args.batch_size, num_workers=args.num_workers,
        )


def validate_live(args, checkpoint, image_paths, queries, gallery):
    import torch
    from PIL import Image
    from tqdm import tqdm
    from validate import score_fiq_predictions
    from vllm_extractor import DEFAULT_VLLM_MODEL, MCoTExtractor, OUTPUT_FIELDS

    sys.path.insert(0, str(FIQ_DIR.parents[1] / "segment"))
    from get_masks import load_segment_pipeline

    model_name = os.environ.get("MCOT_MODEL_NAME", DEFAULT_VLLM_MODEL)
    extractor = MCoTExtractor(
        mode="api", model_name=model_name, device="cpu", strict_json=True,
        api_base=os.environ.get("MCOT_VLLM_BASE_URL", "http://127.0.0.1:8001/v1"),
        api_key=os.environ.get("MCOT_VLLM_API_KEY", "EMPTY"),
    )
    model = load_checkpoint(checkpoint)
    segmenter = load_segment_pipeline(
        device="cuda:0", load_clip=True, visual_only=True,
        ram_pretrained=os.environ["MCOT_RAM_CHECKPOINT"],
        sam_weights=os.environ["MCOT_SAM_CHECKPOINT"],
    )

    def load_image(name):
        with Image.open(image_paths[name]) as image:
            return image.convert("RGB")

    targets = [query["target"] for query in queries]
    query_gallery = list(dict.fromkeys(name for query in queries for name in (query["candidate"], query["target"])))
    query_features, regions = [], {}
    workers = int(os.environ.get("MCOT_BATCH_SIZE", "2"))
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=workers) as pool:
        for start in tqdm(range(0, len(queries), args.batch_size), desc=f"{args.dress_type} live Qwen"):
            batch = queries[start:start + args.batch_size]
            names = [query["candidate"] for query in batch]
            images = [load_image(name) for name in names]
            texts = [". ".join(text.strip().rstrip(".") for text in query["captions"]) + "." for query in batch]
            pending = [pool.submit(extractor.extract, image, text) for image, text in zip(images, texts)]
            features = []
            for name, image in zip(names, images):
                if name not in regions:
                    regions[name] = segmenter.process_image(image, is_draw=False)["seg_features"].cpu()
                features.append(regions[name].cuda())
            outputs = []
            for index, future in enumerate(pending, start):
                try:
                    outputs.append(future.result())
                except Exception as error:
                    raise RuntimeError(f"vLLM failed for {args.dress_type} query {index} ({queries[index]['candidate']}): {error}") from error
            llm_info = {key: [output[key] for output in outputs] for key in OUTPUT_FIELDS}
            query_features.append(model.extract_query(texts, images, features, llm_info))

        gallery_ids = list(dict.fromkeys([*gallery, *query_gallery]))
        embeddings = []
        for start in tqdm(range(0, len(gallery_ids), args.batch_size), desc=f"{args.dress_type} gallery"):
            embeddings.append(model.extract_target([load_image(name) for name in gallery_ids[start:start + args.batch_size]]))
        embeddings = torch.cat(embeddings)
        index = {name: i for i, name in enumerate(gallery_ids)}
        return score_fiq_predictions(
            torch.cat(query_features), targets,
            embeddings[[index[name] for name in query_gallery]], query_gallery,
            embeddings[[index[name] for name in gallery]], gallery,
        )


def main():
    parser = ArgumentParser(description="Audit and evaluate a published MCoT-MVS FashionIQ checkpoint.")
    parser.add_argument("--dress-type", "--dress_type", choices=CATEGORIES, required=True)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--model-path", "--model_path", type=Path)
    weights.add_argument("--weights-dir", type=Path)
    parser.add_argument("--image-dir", type=Path, help="Directory containing 256 × 256 PNG images.")
    parser.add_argument("--raw-image-dir", type=Path, help="Original images used to prepare any missing resized PNG files.")
    parser.add_argument("--seg-feature-dir", type=Path)
    parser.add_argument("--live-vllm", action="store_true", help="Generate reasoning and region features from raw images.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--check-only", action="store_true", help="Audit paths and coverage without resizing or loading model weights.")
    parser.add_argument("--output", type=Path, help="Write the validation report as JSON.")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers must be nonnegative.")

    dataset_dir = FIQ_DIR / "fashionIQ_dataset"
    image_dir = (args.image_dir or dataset_dir / "resized_image").resolve()
    seg_dir = (args.seg_feature_dir or FIQ_DIR / "segment" / "seg_features_vit-h_patch").resolve()
    try:
        checkpoint = (args.model_path or find_checkpoint(args.weights_dir, args.dress_type)).resolve()
        if not checkpoint.is_file():
            raise ValueError(f"Checkpoint does not exist: {checkpoint}")
        report, missing_images, missing_segments, queries, gallery = audit_data(
            args.dress_type, dataset_dir, image_dir, seg_dir, live=args.live_vllm,
        )
        report["checkpoint"] = str(checkpoint)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if missing_segments:
            raise ValueError(f"Missing {len(missing_segments)} reference region feature files, for example {missing_segments[:5]}.")
        if missing_images:
            if args.raw_image_dir is None:
                raise ValueError(f"Missing {len(missing_images)} resized PNGs, for example {missing_images[:5]}. Supply --raw-image-dir to prepare them.")
            raw_images = find_raw_images(args.raw_image_dir, missing_images)
            missing_originals = sorted(set(missing_images) - raw_images.keys())
            if missing_originals:
                raise ValueError(f"Missing {len(missing_originals)} original images, for example {missing_originals[:5]}.")
            if args.live_vllm:
                print(f"Found {len(raw_images)} raw images for live validation.", flush=True)
            elif args.check_only:
                print(f"Found the originals for all {len(raw_images)} missing resized images.", flush=True)
            else:
                print(f"Preparing {len(raw_images)} images in {image_dir}", flush=True)
                prepare_missing_images(raw_images, image_dir)
                report["prepared_images"] = len(raw_images)
                report["missing_resized_images"] = 0
        if not args.check_only:
            if args.live_vllm:
                from vllm_extractor import DEFAULT_VLLM_MODEL
                report["vllm_model"] = os.environ.get("MCOT_MODEL_NAME", DEFAULT_VLLM_MODEL)
                scores = validate_live(args, checkpoint, raw_images, queries, gallery)
            else:
                scores = validate_checkpoint(args, checkpoint, image_dir, seg_dir)
            query_r10, query_r50, split_r10, split_r50 = scores
            report["query_gallery"] = {"recall_at_10": query_r10, "recall_at_50": query_r50, "average": (query_r10 + query_r50) / 2}
            report["split_gallery"] = {"recall_at_10": split_r10, "recall_at_50": split_r50, "average": (split_r10 + split_r50) / 2}
            print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"FashionIQ validation: {error}\n")


if __name__ == "__main__":
    main()
