"""Convert the Kaggle gallery's NumPy IDs to plain strings for the backend."""
import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    allowed = [np.ndarray, np.dtype, np._core.multiarray._reconstruct, np.dtypes.StrDType]
    with torch.serialization.safe_globals(allowed):
        original = torch.load(args.source, map_location="cpu", weights_only=True)
    ids = original["ids"].tolist() if isinstance(original["ids"], np.ndarray) else original["ids"]
    features = original["features"]
    if (not isinstance(ids, list) or not all(isinstance(asin, str) and asin for asin in ids)
            or len(ids) < 5 or len(set(ids)) != len(ids)
            or not isinstance(features, torch.Tensor) or features.shape != (len(ids), 1024)
            or not torch.isfinite(features).all()):
        parser.error("Invalid Toptee gallery IDs or vectors.")
    with args.source.open("rb") as stream:
        # hash_file is not available in the project's Python 3.10 environment.
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    with NamedTemporaryFile(dir=args.destination.parent, suffix=".part", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save({"ids": ids, "features": features, "source_sha256": digest.hexdigest()}, temporary)
        temporary.replace(args.destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Prepared {len(ids)} Kaggle Toptee vectors. Source SHA-256 {digest.hexdigest()}.")


if __name__ == "__main__":
    main()
