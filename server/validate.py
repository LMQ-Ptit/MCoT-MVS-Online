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
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--check-only", action="store_true")
args = parser.parse_args()
weights = DATA / "mcot-mvs-weights-full"
for variable, filename in (("MCOT_RAM_CHECKPOINT", "ram_plus_swin_large_14m.pth"),
                           ("MCOT_SAM_CHECKPOINT", "sam2.1_hiera_large.pt")):
    artifact = Path(os.environ.get(variable, weights / filename))
    if not artifact.is_file() or not artifact.stat().st_size:
        parser.error(f"Missing checkpoint: {artifact}. Run bash server/setup.sh data first.")
    os.environ[variable] = str(artifact)
dest = Path(os.environ["MCOT_RESULTS_DIR"]) / datetime.now(timezone.utc).strftime("validate-%Y%m%d-%H%M%S-%f")
dest.mkdir(parents=True)
rows = []
for category in args.categories:
    report_path = dest / f"{category}.json"
    command = [sys.executable, str(ROOT / "src/fiq_validate.py"), "--dress-type", category,
               "--weights-dir", str(weights),
               "--live-vllm", "--raw-image-dir", str(DATA / "fashion-iq-images"),
               "--batch-size", str(args.batch_size),
               "--output", str(report_path)]
    subprocess.run(command + (["--check-only"] if args.check_only else []), check=True)
    if args.check_only:
        continue
    report = json.loads(report_path.read_text())
    for gallery in ("query_gallery", "split_gallery"):
        rows.append({"category": category, "split": report["split"], "gallery": gallery,
                     "num_queries": report["num_queries"], "gallery_size": report[gallery + "_size"],
                     "checkpoint": report["checkpoint"], "vllm_model": report["vllm_model"], **report[gallery]})
if rows:
    with (dest / "fashioniq_recall.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print(dest)
