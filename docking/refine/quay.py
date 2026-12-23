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
