"""Predict chemically typed interaction sites from a prepared receptor."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .choice._site_geometry import bell, hbond_range, oriented_factors, ramp, unit
from .choice._site_inputs import RESIDUES, Receptor


ELEMENT_GROUPS = ((6,), (7,), (8,), (15, 16), (9, 17, 35, 53))


def element_classes(elements):
    labels = np.zeros(len(elements), dtype=np.int32)
    for i, group in enumerate(ELEMENT_GROUPS, 1):
        labels[np.isin(elements, group)] = i
    return labels


def point_features(receptor, points, center, size):
    """Evaluate radial, directional and enclosure features without a ligand."""
    points = np.asarray(points, dtype=np.float64)
    k = min(64, len(receptor.xyz))
    distance, ids = receptor.tree.query(points, k=k, distance_upper_bound=7.5)
    distance, ids = distance.reshape(len(points), k), ids.reshape(len(points), k)
    valid = np.isfinite(distance)
    distance = np.where(valid, distance, 8.)
    ids = np.where(valid, ids, 0)
    direction = unit(points[:, None] - receptor.xyz[ids])
    types = receptor.types[ids] & valid[..., None]
    gap = distance - receptor.radius[ids]
    features = [distance[:, 0], np.min(np.where(valid, gap, 8.), axis=1),
                np.min(np.where(types, distance[..., None], 8.), axis=1)]
    for radius, width in ((2.4, .35), (3.05, .44), (3.85, .55), (4.9, .7), (6.2, .82)):
        weight = bell(distance, radius, width) * valid
        features.append(np.einsum("pk,pkc->pc", weight, types))
    shell = ramp(distance, 6., 3.2) * valid
    mass = shell.sum(1)
    directional_mass = np.linalg.norm(np.sum(direction * shell[..., None], axis=1), axis=1)
    features.extend((mass, 1. - directional_mass / np.maximum(mass, 1.e-8),
                     np.sum(np.square(np.maximum(0., 1.35 - gap)) * valid, axis=1)))
    residue = receptor.residue[ids]
    features.append(np.column_stack([np.sum(shell * (residue == i), axis=1) for i in range(len(RESIDUES))]))
    flat = ids.ravel()
    donor, acceptor = oriented_factors(direction.reshape(-1, 3), receptor.axes[flat], receptor.degree[flat],
                                       receptor.lone_pair[flat], receptor.normal[flat], receptor.hydrogen[flat])
    polar = hbond_range(distance) * valid
    for angular, roles, satisfied in ((donor, receptor.donor, receptor.h_donor),
                                       (acceptor, receptor.acceptor, receptor.h_acceptor)):
        strength = polar * angular.reshape(distance.shape) * roles[ids]
        available = strength * (1. - .8 * satisfied[ids])
        features.extend((strength.max(1), strength.sum(1), available.max(1), available.sum(1),
                         np.sum(available * receptor.burial[ids], axis=1)))
    charge = receptor.charge[ids]
    features.extend((np.sum(np.exp(-distance / 4.) * charge * valid / np.maximum(distance, 1.), axis=1),
                     np.max(bell(distance, 3.1, .7) * (charge > 0) * valid, axis=1),
                     np.max(bell(distance, 3.1, .7) * (charge < 0) * valid, axis=1),
                     np.max(bell(distance, 2.15, .28) * receptor.metal[ids] * valid, axis=1)))
    if len(receptor.ring_center):
        ring_tree = cKDTree(receptor.ring_center)
        _, ir = ring_tree.query(points, k=1)
        displacement = points - receptor.ring_center[ir]
        vertical = np.abs(np.einsum("pi,pi->p", displacement, receptor.ring_normal[ir]))
        lateral = np.sqrt(np.maximum(0., np.square(displacement).sum(1) - vertical ** 2))
        features.extend((bell(vertical, 3.6, .6) * ramp(lateral, 2.5, .8),
                         bell(lateral, 4.2, .7) * ramp(vertical, 2.3, .5)))
    else:
        features.extend((np.zeros(len(points)), np.zeros(len(points))))
    # The center and dimensions are part of the known-pocket input.
    offset = (points - np.asarray(center)) / (np.asarray(size) / 2.)
    features.extend((np.linalg.norm(offset, axis=1), np.max(np.abs(offset), axis=1)))
    return np.ascontiguousarray(np.column_stack(features), dtype=np.float32)


@lru_cache(maxsize=2)
def load(path):
    import lightgbm

    return lightgbm.Booster(model_file=str(Path(path)))


def predict_sites(model, receptor_path, center, size, elements, *, spacing=.9):
    """Return element-typed local maxima inside the allowed search box."""
    receptor = Receptor.from_cif(receptor_path)
    center, size = np.asarray(center), np.asarray(size)
    axes = [np.linspace(c - s / 2. + .2, c + s / 2. - .2, int(np.ceil(s / spacing)))
            for c, s in zip(center, size, strict=True)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    distance, _ = receptor.tree.query(points)
    points = points[(distance >= 1.65) & (distance <= 6.)]
    if len(points) == 0:
        return np.empty((0, 3)), np.empty(0, dtype=int)
    classifier = load(str(Path(model).resolve()))
    probabilities = np.concatenate([classifier.predict(point_features(receptor, points[start:start + 2048], center, size),
                                                        num_threads=1)
                                    for start in range(0, len(points), 2048)])
    selected, selected_elements = [], []
    elements = np.asarray(elements)
    for group_id, group in enumerate(ELEMENT_GROUPS, 1):
        query = elements[np.isin(elements, group)]
        if not len(query):
            continue
        element = int(np.argmax(np.bincount(query)))
        score = probabilities[:, group_id]
        threshold = max(.035, .35 * float(score.max()))
        order = np.argsort(-score, kind="stable")
        available = np.ones(len(points), dtype=bool)
        count = 0
        for i in order:
            if score[i] < threshold:
                break
            if not available[i]:
                continue
            selected.append(points[i])
            selected_elements.append(element)
            available &= np.square(points - points[i]).sum(1) >= 1.55 ** 2
            count += 1
            if count >= min(24, max(4, 2 * len(query))):
                break
    return np.asarray(selected).reshape(-1, 3), np.asarray(selected_elements, dtype=int)
