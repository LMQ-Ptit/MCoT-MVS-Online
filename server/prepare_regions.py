"""Extract only the FashionIQ validation reference features from the release ZIP."""
import argparse
import json
import os
import shutil
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("archive", type=Path)
parser.add_argument("categories", nargs="+", choices=("dress", "shirt", "toptee"))
args = parser.parse_args()
annotations = Path(__file__).resolve().parents[1] / "data/fiq/llm_data"
dest = Path(os.environ.get("MCOT_DATA_DIR", Path.home() / "mcot-data")) / "seg_features_vit-h_patch"
wanted = {q["candidate"] for category in args.categories
          for q in json.loads((annotations / f"cap_llm.{category}.val.json").read_text(encoding="utf-8"))}
with ZipFile(args.archive) as archive:
    members = {}
    for member in archive.infolist():
        name = PurePosixPath(member.filename.replace("\\", "/"))
        image_id = name.parent.name
        if image_id not in wanted or name.name != "seg_feature.pt":
            continue
        if image_id in members or not member.file_size:
            raise ValueError(f"Duplicate or empty region feature for {image_id}")
        members[image_id] = member
    missing = wanted - members.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} region features, e.g. {sorted(missing)[:5]}")
    for image_id, member in members.items():
        path = dest / image_id / "seg_feature.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            try:
                with archive.open(member) as src:
                    shutil.copyfileobj(src, tmp)
                tmp.close()
                Path(tmp.name).replace(path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
print(f"{len(members)} features in {dest}")
