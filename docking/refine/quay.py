"""Rank cross-docking candidates using sampling, chemistry and template evidence."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import sextant


def features(poses, elements, marker, marker_elements, energy, interactions,
             evidence, preference, atom_adjustment, linear_adjustment, site_adjustment):
    context = sextant.features(poses, elements, marker, marker_elements, energy, interactions)
    scores = np.column_stack((evidence, preference, atom_adjustment, linear_adjustment, site_adjustment))
    relative = (scores - scores.mean(0)) / np.maximum(scores.std(0), .08)
    return np.ascontiguousarray(np.column_stack((context, scores, np.clip(relative, -6, 6))), dtype=np.float32)


@lru_cache(maxsize=2)
def load(path):
    try:
        import lightgbm
    except ImportError as exc:
        raise RuntimeError("Quay requires LightGBM 4.6.0; install benchmarks/requirements.txt") from exc
    return lightgbm.Booster(model_file=str(Path(path)))


def scores(path, *args):
    return load(str(Path(path).resolve())).predict(features(*args), num_threads=1)
