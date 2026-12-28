"""Resonance. Probe the local contact landscape around a proposed pose.

Symmetric displacements and rotations preserve all intramolecular distances.
A measured difference compares poses of one molecule in one pocket. The
finite differences describe the empirical score, not a free energy.
"""

import numpy as np

from docking.rapids import cairn
from docking.tributary import eddy
from . import sites, skin

CHANNELS = (
    "total",
    "contacts",
    "polar_score",
    "area_score",
    "hb",
    "free",
    "clashes",
    "oil",
    "packed",
    "frustrated",
    "satisfied",
    "closed",
)
STATS = ("rise", "best", "spread", "slope", "weak", "stiff", "unstable", "open")
NAMES = [
    f"response_probe.{mode}.{feature}.{stat}"
    for mode in ("shift", "turn")
    for feature in CHANNELS
    for stat in STATS
]
ACTIVE = [j for j in range(373) if j not in (0, 1, 2, 69) and not 244 <= j < 265]


def probes(x, step=0.36):
    """Approximate equal RMS movement per rotation, capped for slender ligands."""
    center = x.mean(0)
    u = x - center
    axes = np.linalg.eigh(u.T @ u)[1].T
    out = [x]
    for v in axes:
        out.extend([x + v * step, x - v * step])
    for v in axes:
        radius = np.sqrt(np.square(np.cross(v, u)).sum() / len(x))
        theta = min(0.25, step / max(radius, 0.1))
        out.extend(
            [u @ eddy.rotation(sign * v * theta) + center for sign in (1.0, -1.0)]
        )
    return np.stack(out)


def differences(values):
    if values.ndim != 3 or values.shape[1] != 13 or not np.isfinite(values).all():
        raise ValueError("Require a center and twelve neighbors")
    d = (values[:, 1:] - values[:, :1]).reshape(len(values), 2, 3, 2, -1)
    even = d.mean(axis=3)
    odd = np.abs(d[:, :, :, 0] - d[:, :, :, 1]) * 0.5
    return np.stack(
        [
            d.mean((2, 3)),
            d.max((2, 3)),
            d.std((2, 3)),
            np.sqrt((odd**2).mean(2)),
            even.max(2),
            even.min(2),
            (even > 0).mean(2),
            (d > 0).mean((2, 3)),
        ],
        axis=-1,
    ).reshape(len(d), -1)


def measure(s, pocket, xyz, energy):
    if (
        xyz.shape[1:] != (len(s.ligand), 3)
        or not len(xyz)
        or np.shape(energy) != (609,)
        or not np.isfinite(energy).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Inconsistent neighborhood")
    points = np.concatenate([probes(x) for x in xyz])
    raw, _ = pocket.measurements(
        points, np.zeros((len(points), 2)), np.zeros((len(points), len(s.hinges)))
    )
    core = cairn.reduce_pairs(raw.astype("f"))
    pn, px = sites.measure(s, points)
    sn, sx = skin.measure(s, points)
    basic = core[:, ACTIVE] @ energy[ACTIVE]
    polar = px @ energy[373:465]
    area = sx @ energy[465:]
    v = np.column_stack(
        [
            basic + polar + area,
            basic,
            polar,
            area,
            px[:, pn.index("polar.directed")],
            px[:, pn.index("polar.free_site")],
            -px[:, pn.index("polar.repulsion")],
            px[:, pn.index("polar.nonpolar")],
            sx[:, sn.index("skin.patch.packing")],
            -sx[:, sn.index("skin.patch.frustrated")],
            sx[:, sn.index("skin.patch.satisfied")],
            sx[:, sn.index("skin.patch.seal")],
        ]
    )
    x = differences(v.reshape(len(xyz), 13, len(CHANNELS))).astype("f")
    if x.shape != (len(xyz), len(NAMES)) or not np.isfinite(x).all():
        raise ValueError("Incomplete landscape")
    return x
