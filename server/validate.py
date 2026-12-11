import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ["MCOT_DATA_DIR"])
parser = argparse.ArgumentParser(description="Evaluate the FashionIQ validation galleries.")
parser.add_argument("categories", choices=("dress", "shirt", "toptee"), nargs="+")
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--num-workers", type=int, default=2)
parser.add_argument("--check-only", action="store_true")
args = parser.parse_args()
dest = Path(os.environ["MCOT_RESULTS_DIR"]) / datetime.now(timezone.utc).strftime("validate-%Y%m%d-%H%M%S-%f")
dest.mkdir(parents=True)
rows = []
for category in args.categories:
    report_path = dest / f"{category}.json"
    command = [sys.executable, str(ROOT / "src/fiq_validate.py"), "--dress-type", category,
               "--weights-dir", str(DATA / "mcot-mvs-weights-full"),
               "--image-dir", str(DATA / "resized_image"), "--raw-image-dir", str(DATA / "fashion-iq-images"),
               "--seg-feature-dir", str(DATA / "seg_features_vit-h_patch"),
               "--batch-size", str(args.batch_size), "--num-workers", str(args.num_workers),
               "--output", str(report_path)]
    subprocess.run(command + (["--check-only"] if args.check_only else []), check=True)
    if args.check_only:
        continue
    report = json.loads(report_path.read_text())
    for gallery in ("query_gallery", "split_gallery"):
        rows.append({"category": category, "split": report["split"], "gallery": gallery,
                     "num_queries": report["num_queries"], "gallery_size": report[gallery + "_size"],
                     "checkpoint": report["checkpoint"], **report[gallery]})
if rows:
    with (dest / "fashioniq_recall.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print(dest)
