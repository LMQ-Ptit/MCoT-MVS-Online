"""Download and check the FashionIQ artifacts used by the RunPod service."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def nonempty(path):
    return path.is_file() and path.stat().st_size > 0


def prepare_dataset(root, slug, required, check_only):
    name = slug.rsplit("/", 1)[1]
    destination = root / name
    missing = [filename for filename in required if not nonempty(destination / filename)]
    if not missing:
        print(f"OK {destination}", flush=True)
        return
    if check_only:
        raise ValueError(f"{destination}: missing or empty files: {', '.join(missing[:8])}")

    from kagglehub import dataset_download

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{name}-", dir=root) as temporary:
        staging = Path(dataset_download(slug, output_dir=str(Path(temporary) / "dataset")))
        # Some Kaggle archives contain an extra subdirectory. The service reads files by basename.
        files = {}
        for path in staging.rglob("*"):
            if nonempty(path):
                files.setdefault(path.name, []).append(path)
        wanted = set(required)
        if name == "fashion-iq-images":
            wanted.update(filename for filename in files if Path(filename).suffix.lower() in {".png", ".jpg", ".jpeg"})
        elif name.startswith("mcot-vectors"):
            wanted.update(filename for filename in files if Path(filename).suffix in {".pt", ".json"})
        for filename in sorted(wanted):
            if len(files.get(filename, ())) != 1:
                raise ValueError(f"{slug}: expected one nonempty {filename}, found {len(files.get(filename, ()))}")
        ready = Path(temporary) / "ready"
        ready.mkdir()
        for filename in sorted(wanted):
            files[filename][0].replace(ready / filename)
        if not destination.exists():
            ready.rename(destination)
        else:
            for source in ready.iterdir():
                target = destination / source.name
                if not nonempty(target):
                    source.replace(target)
    print(f"OK {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check local files without downloading.")
    parser.add_argument("--images-only", action="store_true", help="Prepare only the FashionIQ image dataset.")
    args = parser.parse_args()
    root = Path(os.environ.get("MCOT_DATA_DIR", Path.home() / "mcot-data")).expanduser()
    manifest = Path(__file__).resolve().parents[1] / "configs/fashioniq_qwen_queries.json"
    queries = json.loads(manifest.read_text(encoding="utf-8"))["queries"]
    images = sorted({f"{query[field]}.png" for query in queries for field in ("candidate", "target")})
    image_dataset = ("thichuy/fashion-iq-images", images)
    datasets = [image_dataset] if args.images_only else [
        ("thichuy/mcot-mvs-weights-full", ("dress.pt", "shirt.pt", "toptee.pt",
                                        "ram_plus_swin_large_14m.pth", "sam2.1_hiera_large.pt")),
        ("thichuy/mcot-vectors", ("gallery_dress_vectors.pt",)),
        ("b22dckh099lngminhqu/mcot-vectors-toptee", ("gallery_toptee_vectors.pt",)),
        image_dataset,
    ]
    for slug, required in datasets:
        try:
            prepare_dataset(root, slug, required, args.check)
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            parser.exit(1, f"Data setup failed for {slug}: {error}\n")


if __name__ == "__main__":
    main()
