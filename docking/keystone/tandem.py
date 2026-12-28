"""Tandem. Measure support for a refined pose from independent searches.

Compare each proposed orientation with the highest scoring poses from each
search. Use only coordinates, within-query scores and molecular symmetries.
The quantities have the same scale if a search returns fewer poses.
"""

import numpy as np

from docking.rapids import ford
from . import dovetail


def evidence(poses, scores, fixed, origin, symmetry):
    """Support after refinement. Repeating a whole search has no effect on the others."""
    if (
        len(scores) != len(poses)
        or len(scores) != len(origin)
        or not len(fixed)
        or not np.isfinite(scores).all()
        or not np.isfinite(poses).all()
        or not np.isfinite(fixed).all()
        or set(np.unique(origin)) != {0, 1, 2}
    ):
        raise ValueError("Expected three finite ensembles")
    weights = (scores - scores.max()) / max(0.05, np.std(scores))
    parts = []
    for group in range(3):
        mask = np.flatnonzero(origin == group)
        parts.append(mask[np.argsort(-scores[mask], kind="stable")[:24]])
    active = np.concatenate(parts)
    sample = poses[active]
    # Preserve the whole symmetry mapping, even when evaluating per-atom agreement.
    aligned = np.stack([ford.closest(x, sample, symmetry)[0] for x in fixed])
    delta = ((aligned - fixed[:, None]) ** 2).sum(-1)
    d2 = delta.mean(axis=2)
    columns = {}

    def put(name, data):
        for j in range(3):
            columns[f"witness.{name}.search{j}"] = data[j]
        columns[f"witness.{name}.weakest"] = data.min(0)
        columns[f"witness.{name}.mean"] = data.mean(0)

    groups = origin[active]
    z = weights[active]

    def mass(matrix, power):
        result = []
        for j in range(3):
            mask = groups == j
            e = z[mask]
            w = np.exp(np.maximum(-80.0, power * (e - e.max())))
            result.append(matrix[:, mask] @ (w / w.sum()))
        return np.stack(result)

    for r in (0.8, 1.4, 2.2):
        kernel = np.exp(-0.5 * d2 / r**2)
        put(f"support{r}", np.log(0.005 + mass(kernel, 2.5)))
        if r == 1.4:
            put("count", np.log(0.005 + mass(kernel, 0.0)))
    for r in (0.85, 1.7):
        atom = np.exp(-0.5 * delta / r**2).mean(2)
        put(f"atom{r}", mass(atom, 2.5))
    residual = np.stack([np.sqrt(d2[:, groups == j].min(1)) for j in range(3)])
    put("nearest", np.minimum(4.0, residual))
    local = np.stack(
        [(z[groups == j] - 0.30 * d2[:, groups == j]).max(1) for j in range(3)]
    )
    put("energy", np.maximum(-5.0, local))
    x = np.column_stack(list(columns.values())).astype("f")
    if not np.isfinite(x).all():
        raise ValueError("Bad evidence")
    return list(columns), x


def table(system, pocket, field, guard, xyz, design, origin, rank, force):
    placed, x, terms, ids, _ = dovetail.table(
        system, pocket, field, guard, xyz, design, rank, force
    )
    names, support = evidence(xyz, design @ rank, placed, origin, system.symmetry)
    branch = (origin[ids, None] == np.arange(1, 3)).astype("f")
    return (
        placed,
        np.column_stack((x, support, branch)),
        terms + names + ["witness.reach", "witness.folio"],
    )
