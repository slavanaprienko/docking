"""CPU inference for the numerical decision trees used by Sounder."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from .sounder import schema


@dataclass(frozen=True)
class Forest:
    """Nonnegative child indices address nodes, negative indices encode leaves."""

    roots: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray
    width: int

    def __post_init__(self):
        nodes, leaves = len(self.feature), len(self.value)
        arrays = (self.roots, self.feature, self.left, self.right, self.threshold, self.value)
        if (
            not 1 <= len(self.roots) <= 2048
            or not 1 <= self.width <= 4096
            or not all(a.ndim == 1 and a.flags.c_contiguous for a in arrays)
            or not all(a.dtype == np.int32 for a in arrays[:4])
            or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in arrays[4:])
            or not 1 <= nodes <= 2**20
            or leaves != nodes + len(self.roots)
            or self.feature.min() < 0
            or self.feature.max() >= self.width
            or any(len(a) != nodes for a in (self.left, self.right, self.threshold))
        ):
            raise ValueError("Invalid Sounder tree arrays")
        for ids in (self.roots, self.left, self.right):
            if ids.min() < -leaves or ids.max() >= nodes:
                raise ValueError("Invalid Sounder tree child index")
        for child in (self.left, self.right):
            if np.any((child >= 0) & (child <= np.arange(nodes))):
                raise ValueError("Expected forward-only Sounder tree nodes")
        for a in arrays:
            a.setflags(write=False)

    def predict(self, features):
        x = np.asarray(features, np.float32)
        if x.ndim != 2 or x.shape[1] != self.width or not np.isfinite(x).all():
            raise ValueError("Invalid Sounder model input")
        # Features have been rounded through binary16. No nonzero value can
        # be below the reference library's threshold for dense zeros.
        row = np.arange(len(x))[:, None]
        ids = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        while np.any(ids >= 0):
            current = np.maximum(ids, 0)
            test = x[row, self.feature[current]] <= self.threshold[current]
            ids = np.where(ids < 0, ids, np.where(test, self.left[current], self.right[current]))
        return self.value[~ids].sum(1)


@lru_cache(maxsize=4)
def load(path, expected):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected Sounder forest")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        if str(archive["schema"]) != schema():
            raise ValueError("Incompatible Sounder feature schema")
        arrays = (archive[name] for name in ("roots", "feature", "threshold", "left", "right", "value"))
        return Forest(*arrays, int(archive["width"]))
