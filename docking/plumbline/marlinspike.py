"""Propose flexible starts using only an earlier search of the same query."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.pose_ranking.archive import predict
from docking.refine.shearwater import joints

from .engine import BINARY, diverse

LIMIT = 576
PARENTS = 128
BATCH = 9
OFFSETS = (45, -45, 105, -105, 165, -165)
BRANCH_SEPARATION = 1.0
REFINEMENT_SEED = 17


def _axis(x, a, b):
    direction = x[..., b, :] - x[..., a, :]
    length = np.linalg.norm(direction, axis=-1, keepdims=True)
    if (length < 1e-6).any():
        raise ValueError("Cannot rotate around a zero-length bond")
    return direction / length


def graft(parent, donors, a, b, branch):
    """Join a branch to its parent along the common rotatable bond.

    Rotate a donor by the shortest arc aligning its attachment axis with
    the parent's axis. Keep the parent's A and B exactly. This transfers
    all downstream torsions as a unit, preserving angles at both ends.
    Antiparallel bonds have no unique shortest arc.
    """
    u = _axis(donors, a, b)
    v = _axis(parent, a, b)
    ok = u @ v > -1.0 + 1e-6
    u, donors = u[ok], donors[ok]
    t = np.cross(u, v)[:, None, :]
    r = donors[:, branch] - donors[:, b, None, :]
    first = np.cross(t, r)
    return parent[b] + r + first + np.cross(t, first) / (1 + u @ v)[:, None, None]


def _mates(parent, donors, a, b, branch, limit):
    # Prefer nearby attachment points. Every donor was optimized in this
    # receptor. A distant fragment may lose the contacts that supported it.
    d2 = np.square(donors[:, [a, b]] - parent[[a, b]]).sum((1, 2))
    candidates = graft(parent, donors[np.argsort(d2, kind="stable")], a, b, branch)
    alternatives = [parent[branch]]
    for candidate in candidates:
        if (
            np.square(alternatives - candidate).sum(2).mean(1).min()
            >= BRANCH_SEPARATION**2
        ):
            alternatives.append(candidate)
            if len(alternatives) == limit + 1:
                break
    return alternatives[1:]


def _scan(parent, a, b, branch):
    # Explore the current well's shoulders and the other torsional wells.
    axis = _axis(parent, a, b)
    offsets = np.deg2rad(OFFSETS)
    rotations = Rotation.from_rotvec(offsets[:, None] * axis).as_matrix()
    return (parent[branch] - parent[b]) @ rotations.swapaxes(1, 2) + parent[b]


def propose(graph, xyz, scores, kind, *, limit=LIMIT):
    """Explore different parents, then joints, before exhausting each move."""
    n = graph.GetNumAtoms()
    x = np.asarray(xyz, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if (
        kind not in ("gimbal", "marlinspike")
        or type(limit) is not int
        or not 1 <= limit <= 1152
        or x.shape != (scores.size, n, 3)
        or scores.shape != (len(x),)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid flexible search request")
    order = np.argsort(-scores, kind="stable")[:PARENTS]
    geometry = joints(graph)
    parents = diverse(x, scores, BATCH)
    donors = x[order]
    result = []
    if len(geometry.a):
        # Start with separated binding modes. Additional parents allow a
        # small number of joints to use the same budget as a long chain.
        rest = [i for i in order if i not in parents]
        batches = [parents] + [rest[i : i + BATCH] for i in range(0, len(rest), BATCH)]
        for batch in batches:
            moves = []
            for a, b, mask in zip(geometry.a, geometry.b, geometry.moving, strict=True):
                for i in batch:
                    parent = x[i]
                    if kind == "gimbal":
                        branches = _scan(parent, a, b, mask)
                    else:
                        branches = _mates(parent, donors, a, b, mask, len(OFFSETS))
                    moves.append((parent, mask, branches))
            for k in range(len(OFFSETS)):
                for parent, mask, branches in moves:
                    if k >= len(branches):
                        continue
                    trial = parent.copy()
                    trial[mask] = branches[k]
                    result.append(trial)
                    if len(result) == limit:
                        return np.stack(result)
    return np.asarray(result, dtype=float).reshape(-1, n, 3)


def refine(case, path, trials, *, spacing=0.45, binary=BINARY):
    """Project the trials onto legal query conformers, then optimize freely."""
    trials = np.asarray(trials, dtype=float)
    if (
        trials.ndim != 3
        or not 1 <= len(trials) <= 1152
        or trials.shape[1:] != (len(case.names), 3)
        or not np.isfinite(trials).all()
    ):
        raise ValueError("Invalid trial coordinates")
    file = Path(path).with_suffix(".proposals")
    with file.open("w", encoding="ascii") as stream:
        print("PROPOSALS1", len(trials), len(case.names), file=stream)
        print(*case.names, file=stream)
        np.savetxt(stream, trials.reshape(-1, 3), fmt="%.9g")
    pool = predict(
        binary,
        case.receptor,
        path,
        case.center,
        case.size,
        chain=case.chain or "",
        threads=1,
        seed=REFINEMENT_SEED,
        proposals=file,
        spacing=spacing,
        timeout=240,
    )
    if tuple(pool["ccd_names"]) != case.names:
        raise ValueError("Refined atoms differ from the query")
    return pool
