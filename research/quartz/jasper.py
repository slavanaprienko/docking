"""Jasper compares refined binding modes using single-query physical evidence."""

import numpy as np

from docking.rapids import cairn, ford, sluice, sounding, wick
from docking.tributary import eddy
from .funnel import distinct

AFTER = tuple(j for j in range(3, 112) if j != 69)
# Recompute only coordinate-based terms. The native measurement call also has
# slots for search energies and torsions, which are deliberately ignored.
CHANGE = (
    3,
    6,
    8,
    12,
    13,
    15,
    16,
    17,
    18,
    19,
    22,
    24,
    25,
    26,
    28,
    32,
    33,
    35,
    36,
    37,
    39,
    40,
    48,
    53,
    56,
    61,
    62,
    63,
    70,
    72,
    73,
    74,
    88,
    92,
    95,
    97,
    103,
    104,
    105,
    107,
    109,
    110,
)


def magnitude(x):
    return np.sqrt(np.mean(np.sum(x * x, axis=-1), axis=-1))


def evidence(system, modes, indices, n_first, fullscore):
    z = modes.preference
    support = {}
    support["score"] = fullscore[modes.indices[indices]]
    support["relative"] = z[indices]
    support["rank"] = np.log1p(indices)
    support["gap"] = z[indices] - np.mean(z)
    support["strong"] = np.exp(2.5 * z[indices])
    d2 = modes.d2[indices]
    source = modes.indices < n_first
    from_other = source[indices, None] != source[None, :]
    for scale in (0.0, 1.5, 2.5):
        p = modes.weights(scale)
        for radius in (0.75, 1.05, 1.7, 2.5):
            name = f"{scale:g}.{radius:g}"
            a = np.exp(-0.5 * d2 / radius**2) * p
            amount = a.sum(1)
            support["weight." + name] = amount
            support["log_weight." + name] = np.log(np.maximum(amount, 1e-14))
            support["other_search." + name] = (a * from_other).sum(1)
            support["without_self." + name] = np.log(
                0.005 + np.maximum(0.0, amount - p[indices])
            )
            support["spread." + name] = (a * d2).sum(1) / np.maximum(amount, 1.0e-14)

    # A ligand core can be in the right place across poses that disagree about
    # a flexible substituent. Count the evidence for individual atom positions.
    parts = {}
    polar = np.isin(system.ligand[:, 3], [3, 4, 5, 6, 7, 8, 9, 15, 16])
    ds = np.stack(
        [
            np.sum(
                (
                    ford.closest(modes.points[k], modes.points, system.symmetry)[0]
                    - modes.points[k]
                )
                ** 2,
                axis=-1,
            )
            for k in indices
        ]
    )
    for scale in (0.0, 2.5):
        for radius in (1.0, 2.0):
            p = modes.weights(scale)
            kernel = np.exp(-0.5 * ds / radius**2) * p[None, :, None]
            mass = kernel.sum(1)
            opp = (kernel * from_other[:, :, None]).sum(1)
            name = f"{scale:g}.{radius:g}"
            parts["mean." + name] = mass.mean(1)
            parts["minimum." + name] = mass.min(1)
            parts["maximum." + name] = mass.max(1)
            parts["spread." + name] = mass.std(1)
            parts["log_mean." + name] = np.log(np.maximum(mass, 1.0e-14)).mean(1)
            parts["polar." + name] = (
                mass[:, polar].mean(1) if np.any(polar) else mass.mean(1)
            )
            parts["other." + name] = opp.mean(1)
            parts["other_peak." + name] = opp.max(1)
    return support, parts


def evaluate(system, pocket, coords, design, rank, force, n_first, limit=9):
    scores = design @ rank
    modes = ford.Modes.select(system, coords, scores)
    support = modes.expected(1.05, 2.5)
    picks = distinct(support, modes.d2, limit=limit)
    poses = modes.points[picks]
    z, parts = evidence(system, modes, picks, n_first, scores)
    field = eddy.Field(system)
    guard = sluice.Clearance(system)

    def step(x):
        return field.step(x, force, 1.0)

    avg = np.stack([modes.mean(system, j, 1.25, 2.0) for j in picks])
    moved = np.stack([step(x) for x in avg])
    safe = np.stack([guard.retract(x, 0.80) for x in moved])
    fixed = np.stack([wick.ease(system, x, guard) for x in safe])
    repeat = np.stack([step(x) for x in fixed])
    trace = {}
    for name, delta in (
        ("centering", avg - poses),
        ("force", moved - avg),
        ("repel", safe - moved),
        ("hydrogen", fixed - safe),
        ("total", fixed - poses),
        ("residual", repeat - fixed),
    ):
        trace[name + ".rms"] = magnitude(delta)
        trace[name + ".max"] = np.linalg.norm(delta, axis=-1).max(1)
        trace[name + ".translation"] = np.linalg.norm(delta.mean(1), axis=-1)
    trace["stiffness"] = trace["residual.rms"] / (0.025 + trace["force.rms"])
    trace["same_direction"] = np.sum(
        (repeat - fixed) * (moved - avg), axis=(1, 2)
    ) / len(poses[0])
    trace["gap"] = np.array([guard.gap(x) for x in fixed])
    trace["original_gap"] = np.array([guard.gap(x) for x in poses])
    trace["near_clash"] = np.maximum(0.0, 0.80 - trace["gap"])
    trace["movement_energy"] = np.sum(
        (moved - avg) * (safe - moved), axis=(1, 2)
    ) / len(poses[0])
    # Native measurements for the post-motion positions are frame invariant
    # up to the same fixed search box as the original contact function.
    n = len(picks)
    raw, _ = pocket.measurements(
        fixed, np.zeros((n, 2)), np.zeros((n, len(system.hinges)))
    )
    actual = cairn.reduce_pairs(raw.astype(np.float32))
    original = design[modes.indices[picks]]
    delta = actual - original
    geo = [i for i in range(373) if i not in (0, 1, 2, 69) and not 244 <= i < 265]
    trace["rescore"] = delta[:, geo] @ rank[geo]
    trace["rescored_total"] = trace["rescore"] + z["score"]
    trace["search_energy"] = original[:, 0]
    trace["strain"] = original[:, 2]
    trace["worst_torsion"] = original[:, 69]
    trace["cross_search"] = np.asarray(modes.indices[picks] >= n_first, float)
    key = sounding.names()
    features = {}
    for category, values in (
        ("vote", z),
        ("parts", parts),
        ("move", trace),
        ("after", {key[i]: actual[:, i] for i in AFTER}),
        ("change", {key[i]: delta[:, i] for i in CHANGE}),
    ):
        for label, value in values.items():
            features[f"{category}.{label}"] = value
    matrix = np.column_stack(list(features.values())).astype("f")
    if (
        not np.isfinite(fixed).all()
        or not np.isfinite(matrix).all()
        or 679 + matrix.shape[1] >= 1000
    ):
        raise ValueError("Invalid refined poses, features or budget")
    return fixed, matrix, list(features)
