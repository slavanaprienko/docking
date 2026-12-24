"""Rank cross-docking candidates using sampling, chemistry and template evidence."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import sextant


def features(poses, elements, marker, marker_elements, energy, interactions,
             evidence, preference, atom_adjustment, linear_adjustment, site_adjustment):
    context = sextant.features(poses, elements, marker, marker_elements, energy, interactions)
    scores = np.column_stack((evidence, preference, atom_adjustment, linear_adjustment, site_adjustment))
    relative = (scores - scores.mean(0)) / np.maximum(scores.std(0), .08)
    return np.ascontiguousarray(np.column_stack((context, scores, np.clip(relative, -6, 6))), dtype=np.float32)


# The packaged ranker has 120 equally sized numeric trees. Keep this reader
# restricted to those exact bytes. Other models still use the general runtime.
QUAY_SHA = "109cb94d5de1c04d88b45e0e8b21fa50b8fed761e7e5187c09dd1d6c830ceed3"


class _QuayTrees:
    def __init__(self, raw):
        trees = raw.decode("ascii").split("end of trees", 1)[0].split("\nTree=")[1:]
        rows = [dict(line.split("=", 1) for line in tree.splitlines() if "=" in line)
                for tree in trees]

        def matrix(name, dtype):
            return np.stack([np.fromstring(row[name], dtype=dtype, sep=" ") for row in rows])

        self.feature = matrix("split_feature", np.intp)
        self.threshold = matrix("threshold", np.float64)
        self.left = matrix("left_child", np.intp)
        self.right = matrix("right_child", np.intp)
        self.leaf = matrix("leaf_value", np.float64)

    def predict(self, features, *, num_threads=1):
        x = np.asarray(features)
        if x.ndim != 2 or x.shape[1] != 126 or not np.isfinite(x).all():
            raise ValueError("Quay requires 126 finite features per candidate")
        # LightGBM discards near-zero dense entries at its float32 zero cutoff.
        x = np.where(np.abs(x) <= np.float32(1e-35), 0, x)
        trees = np.arange(len(self.feature))
        rows = np.arange(len(x))[:, None]
        node = np.zeros((len(x), len(trees)), dtype=np.intp)
        # LightGBM uses nonnegative internal nodes and encodes a leaf as ~index.
        while (node >= 0).any():
            key = trees, np.maximum(node, 0)
            left = x[rows, self.feature[key]] <= self.threshold[key]
            child = np.where(left, self.left[key], self.right[key])
            node = np.where(node < 0, node, child)
        # Preserve the model's addition order, including ties between candidates.
        return np.add.accumulate(self.leaf[trees, ~node], axis=1)[:, -1]


@lru_cache(maxsize=2)
def load(path, *, compact=False):
    if compact:
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() == QUAY_SHA:
            return _QuayTrees(raw)
    import lightgbm
    return lightgbm.Booster(model_file=str(Path(path)))


def scores(path, *args):
    return load(str(Path(path).resolve())).predict(features(*args), num_threads=1)


def shortlist_features(poses, elements, energy, interactions, atom_adjustment, displacement,
                       marker=None, marker_elements=None):
    """Score the final ranked shortlist, retaining its original rank and movement."""
    if marker is None:
        terms = np.column_stack([interactions[:, ids].sum(1) / len(elements) for ids in sextant._terms()])
        chemical = np.column_stack((np.asarray(energy) / len(elements), terms))
        relative = (chemical - chemical.mean(0)) / np.maximum(chemical.std(0), .06)
        context = np.column_stack((chemical, np.clip(relative, -6, 6)))
    else:
        context = sextant.features(poses, elements, marker, marker_elements, energy, interactions)
    scores = np.column_stack((np.log1p(np.arange(len(poses))), atom_adjustment, displacement))
    return np.ascontiguousarray(np.column_stack((context, scores)), dtype=np.float32)
