"""Export five fitted full-map NumPy archives to bounded rigid model files."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from ._models import FEATURE_SHA256, FOLDS, FORMAT, MAGIC, MODEL_SCHEMA, WEIGHT_DTYPE, decode


def convert(content):
    with ZipFile(BytesIO(content)) as archive:
        entries = {info.filename: info.file_size for info in archive.infolist()}
        if (len(archive.infolist()) != len(MODEL_SCHEMA)
                or set(entries) != {key + ".npy" for key in MODEL_SCHEMA}
                or max(entries.values()) > 65_536):
            raise ValueError("Unexpected rigid source weight archive")
    with np.load(BytesIO(content), allow_pickle=False) as source:
        parts = [MAGIC]
        for key, shape in MODEL_SCHEMA.items():
            table = source[key]
            if table.dtype != np.float32 or table.shape != shape:
                raise ValueError(f"Unexpected rigid model array {key}")
            parts.append(table.astype(WEIGHT_DTYPE, copy=False).tobytes(order="C"))
        output = b"".join(parts)
    decode(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory with full-0.npz through full-4.npz")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    manifest = {"format": FORMAT, "feature_sha256": FEATURE_SHA256, "folds": []}
    files = {}
    for fold in range(FOLDS):
        source = args.source / f"full-{fold}.npz"
        data = source.read_bytes()
        digest = sha256(data).hexdigest()
        receipt = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        if (receipt.get("shape") is not False or receipt.get("fold") != fold
                or receipt.get("model") != digest):
            raise ValueError(f"Source model receipt disagrees for fold {fold}")
        name = f"fold-{fold}.bin"
        files[name] = convert(data)
        manifest["folds"].append({"file": name, "sha256": sha256(files[name]).hexdigest(),
                                  "source_sha256": digest})
    args.destination.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.destination / name).write_bytes(data)
    text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    (args.destination / "manifest.json").write_bytes(text.encode("utf-8"))


if __name__ == "__main__":
    main()
