"""Generate Tiller's array index from the trusted CPU release checkpoints."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "benchmarks/weights/refinement"
INDEX = ROOT / "docking/refine/tiller.json"


def index_file(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Expected a frozen CPU checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = {name: state[name] for name in ("hidden", "heads", "penalties", "thresholds", "by_pose_count")
              if name in state}
    # Identify tensors from their content. Only the contiguous numerical arrays
    # are used for inference, never checkpoint metadata or optimizer state.
    with ZipFile(path) as z:
        tensors = {z.read(name): name for name in z.namelist() if "/data/" in name}
        if z.read(z.namelist()[0].split("/")[0] + "/byteorder") != b"little":
            raise ValueError("Expected little-endian floats")
    arrays = dict(state["weights"])
    arrays.update({key: x for key, x in state.items() if key.endswith(("_mean", "_scale"))})
    index = {}
    for key, value in arrays.items():
        array = value.numpy()
        if array.dtype != np.dtype("<f4"):
            raise ValueError(key)
        index[key] = [tensors[array.tobytes()], *array.shape]
    return dict(sha256=expected, parameters=sum(v.numel() for v in state["weights"].values()),
                config=config, arrays=index)


def generate():
    manifest = json.loads((WEIGHTS / "trim-profile.json").read_text())
    return {name: index_file(WEIGHTS / name, digest)
            for name, digest in manifest["checkpoints"].items() if name.endswith(".pt")}


if __name__ == "__main__":
    data = generate()
    INDEX.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")
    print("Indexed", sum(item["parameters"] for item in data.values()), "model parameters")
