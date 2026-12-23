"""Cheap template-aware scoring before detailed candidate selection."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import sextant


GEOMETRY_WIDTH = 16
CONTEXT_WIDTH = 14


def features(poses, elements, marker, marker_elements, energy, evidence, preference, site_adjustment):
    geometry, context = sextant.spatial_features(poses, elements, marker, marker_elements, energy)
    relative = (geometry - geometry.mean(0)) / np.maximum(geometry.std(0), .06)
    native = np.column_stack((evidence, preference, site_adjustment))
    native_relative = (native - native.mean(0)) / np.maximum(native.std(0), .08)
    return np.ascontiguousarray(np.column_stack((geometry, np.clip(relative, -6, 6), context,
                                                 native, np.clip(native_relative, -6, 6))), dtype=np.float32)


def from_quay(values):
    """Extract the same early-stage features from an external training archive."""
    width = GEOMETRY_WIDTH + len(sextant._terms())
    offset = 2 * width + CONTEXT_WIDTH
    if values.shape[1] != offset + 10:
        raise ValueError("Unexpected Quay training feature definition")
    columns = np.r_[0:GEOMETRY_WIDTH, width:width + GEOMETRY_WIDTH,
                    2 * width:offset, offset + np.array([0, 1, 4, 5, 6, 9])]
    return np.ascontiguousarray(values[:, columns], dtype=np.float32)


@lru_cache(maxsize=2)
def load(path):
    import lightgbm
    return lightgbm.Booster(model_file=str(Path(path)))


def scores(path, *args):
    return load(str(Path(path).resolve())).predict(features(*args), num_threads=1)
