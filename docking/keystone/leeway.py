"""Leeway. Distinguish a local change in a ligand arm from a different orientation.

The usual pose vote uses one distance over the entire ligand. Here each atom
can have its own uncertainty. Symmetry is resolved by one correspondence for
the entire molecule before calculating the separate atom distances.
"""

import numpy as np
from docking.rapids import ford, sluice, wick
from docking.tributary import eddy


def mapped(points, maps):
    xyz = points - points.mean(axis=(0, 1))
    n, m = xyz.shape[:2]
    x = xyz.reshape(n, -1)
    identity = np.arange(m)
    best = x @ x.T
    selected = np.broadcast_to(identity, (n, n, m)).copy()
    for perm in maps:
        if np.array_equal(perm, identity):
            continue
        sim = x @ xyz[:, perm].reshape(n, -1).T
        hit = sim > best
        selected[hit] = perm
        best[hit] = sim[hit]
    return points[np.arange(n)[None, :, None], selected]


def centrality(system):
    # A cut close to an end affects only a few atoms. Count how often an
    # atom belongs to the smaller of the two branches at a free bond.
    n = len(system.ligand)
    peripheral = np.zeros(n)
    for a, b, _, _, _, *side in system.hinges:
        mask = np.zeros(n, bool)
        mask[side] = True
        if mask.sum() > n / 2:
            mask = ~mask
        if mask.sum() == n / 2:
            continue
        mask[[a, b]] = False
        peripheral += mask
    importance = 0.25 + 0.75 / (1.0 + peripheral)
    return importance / importance.sum()


def support(modes, aligned, core):
    d = ((aligned - modes.points[:, None]) ** 2).sum(3)
    if not np.allclose(d.mean(2), modes.d2, atol=1.0e-7):
        raise ValueError("Different symmetry or units")
    w = modes.weights(2.5)
    vote = modes.expected(1.05, 2.5)
    utility = {
        "strong": vote,
        "cool": modes.expected(1.05, 1.5),
        "hot": modes.expected(1.05, 4.0),
        "small": modes.expected(0.72, 2.5),
        "large": modes.expected(1.55, 2.5),
        "independent": modes.expected(1.05, 2.5, 0.5),
    }
    robust = 6.25 * np.log1p(d / 6.25)
    utility["core"] = np.exp(-0.5 * (d @ core) / 1.05**2) @ w
    utility["soft"] = np.exp(-0.5 * robust.mean(2) / 1.05**2) @ w
    utility["core-soft"] = np.exp(-0.5 * (robust @ core) / 1.05**2) @ w
    for width in (0.85, 1.45):
        local = np.einsum("ijk,j->ik", np.exp(-0.5 * d / width**2), w)
        average = local.mean(1)
        geometric = np.exp(np.log(0.005 + local).mean(1))
        utility[f"atom-{width}"] = average
        utility[f"joint-{width}"] = geometric
        utility[f"blend-{width}"] = np.sqrt(vote * geometric)
    return utility


def project(system, modes, aligned, at):
    x = modes.points[at]
    d = aligned[at] - x
    d2 = (d * d).sum(-1)
    likelihood = modes.weights(2.0)[:, None]
    mass = likelihood * np.exp(-0.5 * d2 / 1.25**2)
    # A distant orientation can reinforce a local coordinate but cannot
    # control the motion of an atom when that atom does not coincide.
    mass *= np.exp(-0.5 * modes.d2[at] / 3.0**2)[:, None]
    residual = (mass[:, :, None] * d).sum(0) / mass.sum(0)[:, None]
    jac = eddy.jacobian(x, system.hinges)
    delta = np.linalg.solve(sluice.metric(jac), jac.T @ residual.ravel())
    return eddy.move(x, system.hinges, sluice.cap(jac, delta, radius=0.9, turn=0.45))


def predictions(system, xyz, scores, force):
    modes = ford.Modes.select(system, xyz, scores)
    align = mapped(modes.points, system.symmetry)
    energy = support(modes, align, centrality(system))
    f = eddy.Field(system)
    g = sluice.Clearance(system)
    store = {}

    def settle(index, atom):
        if (index, atom) not in store:
            mean = (
                project(system, modes, align, index)
                if atom
                else modes.mean(system, index, 1.25, 2.0)
            )
            safe = g.retract(f.step(mean, force, 1.0), 0.8)
            store[index, atom] = wick.ease(system, safe, g)
        return store[index, atom]

    poses = {}
    picks = {}
    for key, score in energy.items():
        index = int(score.argmax())
        for use in (False, True):
            name = key + ("-move" if use else "")
            poses[name] = settle(index, use)
            picks[name] = int(modes.indices[index])
    return poses, picks, g
