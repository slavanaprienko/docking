"""Chaplet. Sample intact rings and retain distinct low-energy ring geometries.

Everything here uses the isolated input molecule. No receptor or experimental
reference geometry enters the choice of the conformer ensemble.
"""

import numpy as np
from . import folio, origami


def cyclic(system):
    return max(map(len, system.mol.GetRingInfo().AtomRings()), default=0) >= 8


def choose(system, limit=16):
    if not cyclic(system) or not 1 <= limit <= 32:
        raise ValueError("Expected a large ring")
    ref = system.ligand[:, :3]
    pairs = origami.locked(system)
    rows = []
    for seed in (2909, 5303):
        values, method = folio.embed(system, count=64, seed=seed)
        rows.extend(values)
    if not rows:
        return [], dict(trials=128, valid=0, selected=0)
    floor = min(v[0] for v in rows)
    options = [
        (e - floor, v - v.mean(0), origami.fixed_distances(v, pairs))
        for e, _, v in rows
        if e <= floor + 16.0
    ]
    used = []
    refs = [origami.fixed_distances(ref, pairs)]
    while len(used) < limit and options:

        def utility(i):
            e, _, d = options[i]
            novelty = min(float(np.sqrt(np.mean(np.square(d - r)))) for r in refs)
            return novelty - 0.025 * e

        at = (
            max(range(len(options)), key=utility)
            if used
            else min(range(len(options)), key=lambda i: options[i][0])
        )
        _, coords, dist = options.pop(at)
        if min(float(np.sqrt(np.mean(np.square(dist - r)))) for r in refs) < 0.09:
            continue
        used.append(coords)
        refs.append(dist)
    return used, dict(trials=128, valid=len(rows), selected=len(used))
