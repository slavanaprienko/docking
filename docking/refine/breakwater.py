"""Breakwater. Compare the contacts each residue makes across competing poses.

Ligand-centered descriptors cannot tell whether several atoms reach the same
receptor partner. Here each row describes one residue. Different receptor
atoms and different query atoms are counted separately before pooling.
"""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .choice._environment import AtomEnvironment
from .choice._site_inputs import RESIDUES
from .choice._site_geometry import (
    bell,
    bond_axes,
    hbond_range,
    max_at,
    min_at,
    oriented_factors,
    ramp,
    ring_geometry,
    sum_at,
    unit,
)

VERSION = "breakwater-1"
RESIDUE_LIMIT = 40
CONTACTS = (
    "contact",
    "inner",
    "polar",
    "lig_donor",
    "lig_acceptor",
    "ion",
    "hydrophobic",
    "aromatic",
    "backbone",
    "metal",
    "buried",
    "unsatisfied",
)


@dataclass(frozen=True)
class Interface:
    residue: np.ndarray
    static: np.ndarray
    values: np.ndarray


def interface(receptor, ligand, names, poses, center, chain=None):
    env = AtomEnvironment.from_files(receptor, ligand, chain=chain)
    if tuple(names) != tuple(env.atom_names):
        raise ValueError("Breakwater needs positions in query atom order")
    xyz = np.asarray(poses, dtype=float)
    center = np.asarray(center, float)
    if (
        xyz.ndim != 3
        or xyz.shape[1:] != (len(names), 3)
        or not len(xyz)
        or not np.isfinite(xyz).all()
        or center.shape != (3,)
        or not np.isfinite(center).all()
    ):
        raise ValueError("Expected finite query placements and a box center")
    return contacts(env, xyz, center)


def contacts(env, xyz, center):
    rec, lig = env.receptor, env.ligand
    count, atoms = xyz.shape[:2]
    pairs = cKDTree(xyz.reshape(-1, 3)).sparse_distance_matrix(rec.tree, 6.5, output_type="ndarray")
    i, j, d = pairs["i"], pairs["j"], pairs["v"]
    # Select a short list using the receptor and the candidate set alone.
    # The task order has no influence on the set of receptor residues.
    n = rec.residue_index.max() + 1
    closest = min_at(d, rec.residue_index[j], n, 6.5)
    radial = np.linalg.norm(rec.xyz - center, axis=1)
    distance = min_at(radial, rec.residue_index, n, 1.0e6)
    votes = sum_at(ramp(d, 5.5, 3.6), rec.residue_index[j], n) / count
    strength = np.log1p(votes) - 0.26 * closest - 0.07 * distance
    rows = np.argsort(-strength, kind="stable")[:RESIDUE_LIMIT]
    rows = rows[distance[rows] < 1.0e6]
    if not len(rows):
        raise ValueError("No receptor residues")
    index = np.full(n, -1, np.intp)
    index[rows] = np.arange(len(rows))
    residue = index[rec.residue_index]
    include = residue[j] >= 0
    i, j, d = i[include], j[include], d[include]
    p, a = np.divmod(i, atoms)
    slots = p * len(rows) + residue[j]
    total = count * len(rows)
    keep = residue >= 0
    ids = np.flatnonzero(keep)
    first = ids[np.argsort(residue[ids], kind="stable")[np.r_[0, np.cumsum(np.bincount(residue[ids]))[:-1]]]]
    static = np.column_stack(
        [
            np.eye(len(RESIDUES))[rec.residue[first]],
            distance[rows],
            closest[rows],
            np.log1p(votes[rows]),
            *[
                max_at(value[ids], residue[ids], len(rows))
                for value in (
                    rec.hydrophobic,
                    rec.metal,
                    rec.donor,
                    rec.acceptor,
                    rec.charge,
                    -rec.charge,
                    rec.burial,
                    rec.burial * rec.donor * (1.0 - rec.h_donor),
                    rec.burial * rec.acceptor * (1.0 - rec.h_acceptor),
                )
            ],
        ]
    )
    h = hbond_range(d)
    donor = lig.donor[a] & rec.acceptor[j]
    acceptor = lig.acceptor[a] & rec.donor[j]
    polar = donor | acceptor
    al, degree, _ = bond_axes(xyz, lig.edges)
    _, _, normal = ring_geometry(xyz, lig.rings)
    which = np.flatnonzero(polar & (h > 0))
    u, v, t = a[which], j[which], p[which]
    direction = unit(rec.xyz[v] - xyz[t, u])
    ligand_d, ligand_a = oriented_factors(
        direction, al[t, u], degree[u], lig.lone_pair[u], normal[t, u], np.zeros((len(t), 1, 3))
    )
    receptor_d, receptor_a = oriented_factors(
        -direction, rec.axes[v], rec.degree[v], rec.lone_pair[v], rec.normal[v], rec.hydrogen[v]
    )
    hd = np.zeros(len(d))
    ha = np.zeros(len(d))
    hd[which] = h[which] * donor[which] * ligand_d * receptor_a
    ha[which] = h[which] * acceptor[which] * ligand_a * receptor_d
    charge = lig.description[a, 1] * rec.charge[j]
    gap = d - rec.radius[j] - lig.description[a, 2]
    patch = ramp(d, 5.1, 3.7)
    hydro = rec.hydrophobic[j] & lig.hydrophobic[a]
    aromatic = rec.types[j, 8:10].any(1) & (lig.description[a, 6] > 0)
    metal = rec.metal[j] & (lig.acceptor[a] | (lig.description[a, 1] < 0))
    free = np.maximum(rec.acceptor[j] * (1 - rec.h_acceptor[j]), rec.donor[j] * (1 - rec.h_donor[j]))
    signals = [
        patch,
        ramp(d, 4.0, 3.3),
        h * polar,
        hd,
        ha,
        patch * np.maximum(-charge, 0),
        patch * hydro,
        patch * aromatic,
        patch * rec.backbone[j],
        bell(d, 2.3, 0.45) * metal,
        patch * rec.burial[j],
        patch * free * rec.burial[j] * (~polar),
    ]
    assert len(signals) == len(CONTACTS)
    pooled = [max_at(s, slots, total) for s in signals]
    pooled += [np.log1p(sum_at(s, slots, total)) for s in signals]
    pooled += [
        min_at(d, slots, total, 6.5),
        min_at(gap, slots, total, 3.5),
        max_at(np.maximum(charge, 0) * patch, slots, total),
        max_at(-gap * (~polar) * (~metal), slots, total),
        max_at(h * (lig.donor[a] & rec.donor[j]) * (~polar), slots, total),
        max_at(h * (lig.acceptor[a] & rec.acceptor[j]) * (~polar), slots, total),
        max_at(free * rec.burial[j] * np.maximum(hd, ha), slots, total),
        max_at(np.maximum(hd, ha) * rec.backbone[j], slots, total),
        max_at(bell(d, 3.3, 0.45) * (lig.description[a, 22] > 0) * rec.acceptor[j], slots, total),
    ]
    # Count distinct partners and quantify competition for a single receptor
    # donor or acceptor. More atom pairs do not imply more satisfied groups.
    for partner, width in ((a, atoms), (j, len(rec.xyz))):
        unique, ix = np.unique(slots * width + partner, return_inverse=True)
        block = unique // width
        strongest = max_at(hd + ha, ix, len(unique))
        excess = sum_at(hd + ha, ix, len(unique)) - strongest
        for v in (max_at(patch, ix, len(unique)), strongest, excess):
            pooled.append(np.log1p(sum_at(v, block, total)))
    values = np.stack(pooled, -1).reshape(count, len(rows), -1)
    if not np.isfinite(values).all() or not np.isfinite(static).all():
        raise ValueError("Invalid interface")
    return Interface(rows, static.astype(np.float16), values.astype(np.float16))


def predict(weights, static, values, descriptors):
    """Portable CPU vote in shortlist order, independent of residue order."""
    from scipy.special import expit, softmax
    from .gannet import linear, norm, silu, standard

    count, residues = values.shape[:2]
    if (
        values.shape != (count, residues, 39)
        or static.shape != (residues, 33)
        or descriptors.shape != (count, 585)
        or not count
        or not residues
        or not all(np.isfinite(a).all() for a in (static, values, descriptors))
    ):
        raise ValueError("Unexpected Breakwater inputs")
    raw = values.astype(np.float32)
    observed = np.concatenate(
        (raw[..., [0, 1, 2, 8, 6]], np.maximum(raw[..., :1] - raw[..., 8:9], 0.0)), axis=-1
    )
    s = standard(static, weights, "static")
    x = standard(raw, weights, "local")
    desc = standard(descriptors, weights, "features")
    p = silu(norm(linear(desc, weights, "pose"), weights, "norm"))
    r = linear(s, weights, "residue")
    a = silu(norm(linear(x, weights, "contact") + r[None], weights, "link"))
    attention = softmax(linear(a, weights, "focus") + linear(p, weights, "prior")[:, None], axis=0)
    context = np.concatenate((r, a.mean(0), (attention * a).sum(0)), axis=-1)
    site = silu(linear(context, weights, "compare"))
    expected = expit(linear(site, weights, "expected"))
    compare = np.concatenate(
        (a, a - a.mean(0, keepdims=True), a - site[None], observed, expected[None] * observed), axis=-1
    )
    a = norm(a + silu(linear(compare, weights, "combine")), weights, "combine_norm")
    quality = linear(a, weights, "quality")
    focus = softmax(quality[..., 2:], axis=1)
    pooled = (focus.transpose(0, 2, 1) @ a).reshape(count, -1)
    context = np.concatenate((pooled, a.mean(1), a.max(1), quality.mean(1), p, p - p.mean(0)), axis=-1)
    hidden = silu(norm(linear(context, weights, "pool"), weights, "pool_norm"))
    vote = linear(hidden, weights, "out")[:, 0]
    if not np.isfinite(vote).all():
        raise ValueError("Nonfinite Breakwater vote")
    return vote


@lru_cache(maxsize=2)
def load(path, expected):
    from .sounder import schema

    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("Breakwater checksum mismatch")
    with np.load(BytesIO(data), allow_pickle=False) as pack:
        if str(pack["version"]) != VERSION or str(pack["schema"]) != schema():
            raise ValueError("Unsupported Breakwater checkpoint")
        return {k: pack[k] for k in pack if k not in ("version", "schema")}
