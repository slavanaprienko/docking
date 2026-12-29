"""Two empirical scores evaluated on every orientation, including competitors."""

import numpy as np

from docking.keystone.resonance import ACTIVE
from research.keystone import motif, lattice, vault
from research.quartz import nested
from .samples import require


def matched(t, s, jade, root):
    """For a fitting case in fold B of split A, both fits exclude A and B."""
    controls, _, _ = vault.roster(t, root)
    shadow, _, _ = lattice.verified(t, root)
    foundation, _ = nested.verified(t, controls, root / "intersections.json")
    original, _ = motif.folds(t, jade, surface=root / "shoal-fit.json")
    records = {}
    for k, (m, _) in original.items():
        records[k, k] = (m[lattice.ENERGY], m["jade"])
    for key, (p, f) in shadow.items():
        q, g = foundation[key]
        require(np.array_equal(f, g), "Different force fields")
        records[key] = (p, q)
    require(len(records) == 15, "Missing intersection")
    blocks = s.fold[s.check][s.case]
    destination = np.column_stack(
        [np.minimum(s.fold, blocks), np.maximum(s.fold, blocks)]
    )
    require(
        np.array_equal(destination[:, 0] == destination[:, 1], s.outer),
        "Incorrect fold relation",
    )
    return records, destination


def matrix(values, registry):
    """Weight each previously fitted physical component on the same final pose."""
    a, b = registry
    # No torsions or optimization history are present in the final coordinates.
    require(len(a) == 609 and len(b) == 373, "Unexpected scoring coefficients")
    coeff = np.zeros((609, 5))
    coeff[ACTIVE, 0] = a[ACTIVE]
    coeff[373:465, 1] = a[373:465]
    coeff[465:, 2] = a[465:]
    coeff[ACTIVE, 3] = b[ACTIVE]
    coeff[:, 4] = coeff[:, :3].sum(1)
    return values[:, :609] @ coeff


def recalculate(s, x, records, assignment):
    keys = np.repeat(assignment, s.width, axis=0)
    y = np.full((len(x), 5), np.nan)
    for k, values in records.items():
        idx = np.flatnonzero((keys == k).all(axis=1))
        for start in range(0, len(idx), 10000):
            use = idx[start : start + 10000]
            y[use] = matrix(x[use], values)
    require(np.isfinite(y).all(), "Incomplete evaluations")
    return y.astype("f")
