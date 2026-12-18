"""Bounded model reader and numerical tree inference."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ._environment import FEATURE_NAMES

MAGIC = b"FDCHOICE\x01"
TREE_COUNT = 128
FOLD_COUNT = 5
MAX_DEPTH = 6
MAX_LEAVES = 23
MAX_NODES = MAX_LEAVES - 1
TREE_DTYPE = np.dtype([
    ("leaves", "u1"),
    ("feature", "u1", MAX_NODES),
    ("threshold", "<f8", MAX_NODES),
    ("left", "i1", MAX_NODES),
    ("right", "i1", MAX_NODES),
    ("value", "<f8", MAX_LEAVES),
])
MODEL_SIZE = len(MAGIC) + TREE_COUNT * TREE_DTYPE.itemsize
FEATURE_SHA256 = sha256("\n".join(FEATURE_NAMES).encode("utf-8")).hexdigest()


def _read_fixed(path: Path, limit: int) -> bytes:
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Choice model file exceeds size limit: {path.name}")
    return data


def _validate_tree(tree: np.void) -> None:
    leaves = int(tree["leaves"])
    if not 2 <= leaves <= MAX_LEAVES:
        raise ValueError("Invalid leaf count in choice tree")
    nodes = leaves - 1
    if np.any(tree["feature"][:nodes] >= len(FEATURE_NAMES)):
        raise ValueError("Out-of-range feature in choice tree")
    if not (np.isfinite(tree["threshold"]).all() and np.isfinite(tree["value"]).all()):
        raise ValueError("Non-finite threshold or leaf in choice tree")
    visited = set()
    pending = [(0, 0)]
    while pending:
        child, depth = pending.pop()
        if depth > MAX_DEPTH or not -leaves <= child < nodes or child in visited:
            raise ValueError("Invalid child or depth in choice tree")
        visited.add(child)
        if child >= 0:
            pending.append((int(tree["left"][child]), depth + 1))
            pending.append((int(tree["right"][child]), depth + 1))
    if len(visited) != leaves + nodes:
        raise ValueError("Unreachable nodes in choice tree")


@dataclass(frozen=True)
class Forest:
    """A numerical, scalar forest with finite feature inputs."""

    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray

    @classmethod
    def from_bytes(cls, data: bytes) -> "Forest":
        if not isinstance(data, bytes) or len(data) != MODEL_SIZE or not data.startswith(MAGIC):
            raise ValueError("Invalid choice model header or length")
        trees = np.frombuffer(data, dtype=TREE_DTYPE, count=TREE_COUNT, offset=len(MAGIC))
        for tree in trees:
            _validate_tree(tree)
        fields = tuple(np.ascontiguousarray(trees[key])
                       for key in ("feature", "threshold", "left", "right", "value"))
        for field in fields:
            field.flags.writeable = False
        return cls(*fields)

    def predict(self, values: np.ndarray) -> np.ndarray:
        if (values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES)
                or not np.isfinite(values).all()):
            raise ValueError("Expected a finite choice feature matrix")
        result = np.empty(len(values), dtype=np.float64)
        tree = np.arange(TREE_COUNT)
        for start in range(0, len(values), 512):
            block = values[start:start + 512]
            row = np.arange(len(block))[:, None]
            node = np.zeros((len(block), TREE_COUNT), dtype=np.int8)
            for _ in range(MAX_DEPTH):
                current = np.maximum(node, 0)
                left = block[row, self.feature[tree, current]] <= self.threshold[tree, current]
                child = np.where(left, self.left[tree, current], self.right[tree, current])
                node = np.where(node >= 0, child, node)
            leaves = self.value[tree, -node - 1]
            # Match the original sequential, double-precision sum over trees.
            result[start:start + len(block)] = np.add.accumulate(leaves, axis=1)[:, -1]
        return result


def _hex_digest(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


@lru_cache(maxsize=2)
def load_forests(model_dir: Path) -> tuple[Forest, ...]:
    """Load and cache a model directory treated as immutable for the process."""
    raw = _read_fixed(model_dir / "manifest.json", 8192)
    try:
        manifest = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError("Invalid choice model manifest JSON") from exc
    if (not isinstance(manifest, dict)
            or manifest.get("format") != "fixed-dock-choice-v1"
            or manifest.get("feature_sha256") != FEATURE_SHA256):
        raise ValueError("Incompatible choice model manifest")
    folds = manifest.get("folds")
    if not isinstance(folds, list) or len(folds) != FOLD_COUNT:
        raise ValueError("Expected five choice model folds")
    forests = []
    for index, entry in enumerate(folds):
        name = f"fold-{index}.bin"
        if (not isinstance(entry, dict) or entry.get("file") != name
                or not _hex_digest(entry.get("sha256"))):
            raise ValueError("Invalid choice fold manifest entry")
        data = _read_fixed(model_dir / name, MODEL_SIZE)
        if sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"Choice model checksum mismatch: {name}")
        forests.append(Forest.from_bytes(data))
    return tuple(forests)
