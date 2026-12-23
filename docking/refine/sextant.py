"""Template-conditioned pose ranking with transferable chemical and geometric features."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from . import physics, rosette, mosaic


@lru_cache(maxsize=1)
def _terms():
    groups = {}
    for index, name in enumerate(physics.NAMES):
        parts = name.split('.')
        groups.setdefault((parts[0], parts[-1]), []).append(index)
    return tuple(np.asarray(indices) for indices in groups.values())


def spatial_features(poses, elements, marker, marker_elements, energy):
    """Calculate template overlap and composition without detailed receptor scoring."""
    poses = np.asarray(poses, dtype=float)
    if marker is None:
        geometry = np.zeros((len(poses), 16))
        geometry[:, -1] = np.asarray(energy) / len(elements)
        context = np.zeros((len(poses), 14))
        context[:, 0] = np.log1p(len(elements))
        return geometry, context
    elements, marker_elements = np.asarray(elements), np.asarray(marker_elements)
    query_count, marker_count = len(elements), len(marker_elements)
    score = rosette.score(poses, elements, marker, marker_elements)
    shape = mosaic.score(poses, elements, marker, marker_elements)[:, :2]
    query_environment = rosette.neighborhoods(poses[0], elements)
    marker_environment = rosette.neighborhoods(marker, marker_elements)
    chemical = cdist(query_environment, marker_environment, 'sqeuclidean')
    cost = 1.7 * np.log1p(.6 * chemical) + 3.5 * (elements[:, None] != marker_elements)
    batch = max(1, 131072 // cost.size)
    matches = []
    for start in range(0, len(poses), batch):
        xyz = poses[start:start + batch]
        distance = cdist(xyz.reshape(-1, 3), marker, 'sqeuclidean').reshape(len(xyz), *cost.shape)
        typed_distance = distance + cost
        current = []
        for d in (distance, typed_distance):
            for width in (1.5, 3., 6.):
                current.extend((np.exp(-d.min(2) / width).mean(1), np.exp(-d.min(1) / width).mean(1)))
        matches.append(np.column_stack(current))
    matches = np.concatenate(matches)
    energy = np.asarray(energy) / query_count
    geometry = np.column_stack((score, shape, matches, energy))
    composition = [abs(np.mean(elements == z) - np.mean(marker_elements == z)) for z in (6, 7, 8, 9, 16, 17, 35)]
    context = np.array([np.log1p(query_count), np.log1p(marker_count), np.log(query_count / marker_count),
                        *composition, score.max(), score.std(), *shape.max(0)])
    return geometry, np.broadcast_to(context, (len(geometry), len(context)))


def features(poses, elements, marker, marker_elements, energy, interactions):
    """Describe both a candidate's fit and whether the template gives reliable guidance."""
    geometry, context = spatial_features(poses, elements, marker, marker_elements, energy)
    # Aggregate the existing interaction basis by physical term. The model
    # learns when geometry should override an interaction or strain penalty.
    terms = np.column_stack([interactions[:, ids].sum(1) / len(elements) for ids in _terms()])
    raw = np.column_stack((geometry, terms))
    relative = (raw - raw.mean(0)) / np.maximum(raw.std(0), .06)
    return np.ascontiguousarray(np.column_stack((raw, np.clip(relative, -6, 6),
                                                 context)), dtype=np.float32)


@lru_cache(maxsize=3)
def load(path):
    import lightgbm
    return lightgbm.Booster(model_file=str(Path(path)))


def scores(path, poses, elements, marker, marker_elements, energy, interactions):
    values = features(poses, elements, marker, marker_elements, energy, interactions)
    return load(str(Path(path).resolve())).predict(values, num_threads=1)
