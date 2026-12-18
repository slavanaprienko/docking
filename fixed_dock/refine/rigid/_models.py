"""Fixed-size, checksummed NumPy weights for the five-fold rigid ensemble."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ._native import SCALAR_NAMES, VECTOR_NAMES

MAGIC = b"FDRIGID\x01"
FORMAT = "fixed-dock-rigid-full-v1"
FOLDS = 5
LAYERS = ("inner", "middle", "head")
WIDTH = len(SCALAR_NAMES) + 3 * len(VECTOR_NAMES) + 1
MODEL_SCHEMA = {
    "inner_weight": (48, WIDTH), "inner_bias": (48,),
    "middle_weight": (48, 48), "middle_bias": (48,),
    "head_weight": (len(VECTOR_NAMES), 48), "head_bias": (len(VECTOR_NAMES),),
}
WEIGHT_DTYPE = np.dtype("<f4")
MODEL_SIZE = len(MAGIC) + WEIGHT_DTYPE.itemsize * sum(np.prod(s) for s in MODEL_SCHEMA.values())
FEATURE_SHA256 = sha256("\n".join((*SCALAR_NAMES, *VECTOR_NAMES)).encode("utf-8")).hexdigest()


def decode(data):
    if not isinstance(data, bytes) or len(data) != MODEL_SIZE or not data.startswith(MAGIC):
        raise ValueError("Invalid rigid model header or length")
    payload = np.frombuffer(data, dtype=WEIGHT_DTYPE, offset=len(MAGIC))
    if not np.isfinite(payload).all():
        raise ValueError("Non-finite rigid model weights")
    cursor = 0
    layers = []
    for name in LAYERS:
        weight, bias = MODEL_SCHEMA[f"{name}_weight"], MODEL_SCHEMA[f"{name}_bias"]
        end = cursor + weight[0] * weight[1]
        layers.append((payload[cursor:end].reshape(weight), payload[end:end + bias[0]]))
        cursor = end + bias[0]
    return tuple(layers)


def _read(path, limit):
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Rigid model file exceeds size limit: {path.name}")
    return data


@lru_cache(maxsize=2)
def load(model_dir: Path):
    try:
        manifest = json.loads(_read(model_dir / "manifest.json", 8192))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid rigid model manifest JSON") from exc
    if (not isinstance(manifest, dict) or manifest.get("format") != FORMAT
            or manifest.get("feature_sha256") != FEATURE_SHA256):
        raise ValueError("Incompatible rigid model manifest")
    folds = manifest.get("folds")
    if not isinstance(folds, list) or len(folds) != FOLDS:
        raise ValueError("Expected five rigid model folds")
    models = []
    for fold, entry in enumerate(folds):
        name = f"fold-{fold}.bin"
        if not isinstance(entry, dict) or entry.get("file") != name:
            raise ValueError("Invalid rigid model fold entry")
        data = _read(model_dir / name, MODEL_SIZE)
        if sha256(data).hexdigest() != entry.get("sha256"):
            raise ValueError(f"Rigid model checksum mismatch: {name}")
        models.append(decode(data))
    return tuple(models)
