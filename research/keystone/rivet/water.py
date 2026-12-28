"""Dewpoint. Receptor-only water probes, displacement and bridge competition.

The same proposed oxygen can be excluded or retained. Retained waters can
connect a polar group to a receptor site. This is a geometric diagnostic,
without water free energies, a ligand template or experimentally placed waters.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

from docking.tributary.chemistry import K
from docking.keystone.sites import types
from .contacts import axes, direction, receptor, unit


NAMES = (
    "overlap_polar",
    "overlap_mismatch",
    "overlap_nonpolar",
    "displaced_network",
    "displaced_single",
    "displaced_charged",
    "displaced_open",
    "excluded_unsatisfied",
    "direct",
    "bridge",
    "bridge_cost",
    "buried_bridge",
    "charged_bridge",
    "second_partner",
    "direct_short",
    "buried_unmatched_polar",
)


def dot(a, b):
    return np.sum(a * b, axis=-1)


@dataclass
class Waters:
    # Indices into the polar-site arrays of the receptor.
    anchor: np.ndarray
    pos: np.ndarray
    strength: np.ndarray
    extra: np.ndarray


def separate(points, strength, radius=2.45):
    """Greedy exclusion in descending site score. No ligand information."""
    if not len(points):
        return np.empty(0, int)
    keep = []
    neighbours = cKDTree(points).query_ball_point(points, radius)
    free = np.ones(len(points), bool)
    # Round near ties to avoid changes from a rigid change of coordinates.
    for i in np.argsort(-np.round(strength, 9), kind="stable"):
        if free[i]:
            keep.append(i)
            free[neighbours[i]] = False
    return np.array(keep)


def propose(protein, p, anchors):
    """One oxygen per polar receptor atom at most. Score the empty pocket."""
    empty = Waters(np.empty(0, int), np.empty((0, 3)), np.empty(0), np.empty(0))
    if not len(anchors) or len(protein) < 3:
        return empty
    tree = cKDTree(protein[:, :3])
    xyz = p.points[anchors]
    out = p.out[anchors]
    neighbours = tree.query(xyz, k=min(len(protein), 10))[1]
    offsets = protein[neighbours, :3] - xyz[:, None, :]
    side = offsets - dot(offsets, out[:, None, :])[:, :, None] * out[:, None, :]
    noncollinear = dot(side, side) > 0.01
    e = unit(side[np.arange(len(anchors)), noncollinear.argmax(axis=1)])
    f = np.cross(out, e)
    # Use a local molecular frame rather than axes tied to the input file.
    t = np.arange(12)
    phi = (2 * np.pi / 8) * np.where(t < 8, t, 2 * t + 1)
    cosine = np.where(
        p.degree[anchors, None] == 1,
        np.where(t < 8, 0.50, 0.85),
        np.where(t < 8, 0.875, 1.0),
    )
    u = out[:, None, :] * cosine[:, :, None] + np.sqrt(1 - cosine**2)[:, :, None] * (
        np.cos(phi)[:, None] * e[:, None, :] + np.sin(phi)[:, None] * f[:, None, :]
    )
    points = (xyz[:, None, :] + 2.85 * u).reshape(-1, 3)
    d, near = tree.query(points, k=min(len(protein), 8))
    k = protein[near, 3].astype(int)
    polar = np.isin(k, [K[s] for s in ("O", "O-", "OH", "NH", "N+", "Na", "NHx")])
    clear = (d >= np.where(polar, 2.46, 2.91)).all(axis=1)
    # Check the depth and geometry of a possible second protein partner.
    d2, j = p.tree.query(points, k=min(len(p.points), 8))
    if d2.ndim == 1:
        d2 = d2[:, None]
        j = j[:, None]
    v = unit(points[:, None, :] - p.points[j])
    line = dot(v, u.reshape(-1, 1, 3))
    second = (j != np.repeat(anchors, 12)[:, None]) & (p.roles[j] != 3)
    score = second * np.exp(
        -0.5 * ((d2 - 2.85) / 0.35) ** 2 - 0.5 * ((line + 0.33) / 0.33) ** 2
    )
    score *= direction(dot(v, p.out[j]), p.degree[j])
    extra = score.max(axis=1).reshape(-1, 12)
    axial = direction(cosine, p.degree[anchors, None])
    rank = axial * (0.48 + 0.38 * extra + 0.14 * p.priority[anchors, None])
    rank *= clear.reshape(-1, 12)
    rank *= noncollinear.any(axis=1)[:, None] & (dot(out, out)[:, None] > 0.5)
    pick = rank.round(9).argmax(axis=1)
    value = rank[np.arange(len(pick)), pick]
    valid = np.flatnonzero(value > 0.20)
    if not len(valid):
        return empty
    w = points.reshape(-1, 12, 3)[np.arange(len(pick)), pick]
    m = valid[separate(w[valid], value[valid])]
    return Waters(m, w[m], value[m], extra[m, pick[m]])


def compete(direct, bridge):
    """Permit a direct link or one mediated link, never both on the same site."""
    if direct.shape != bridge.shape or direct.ndim != 2:
        raise ValueError("Expected two ligand-by-receptor matrices")
    d = np.zeros_like(direct)
    b = np.zeros_like(bridge)
    scores = np.maximum(direct, bridge)
    ii = np.flatnonzero(scores.any(axis=1))
    jj = np.flatnonzero(scores.any(axis=0))
    if len(ii) and len(jj):
        i, j = linear_sum_assignment(scores[np.ix_(ii, jj)], maximize=True)
        i, j = ii[i], jj[j]
        take = bridge[i, j] > direct[i, j]
        d[i[~take], j[~take]] = direct[i[~take], j[~take]]
        b[i[take], j[take]] = bridge[i[take], j[take]]
    return d, b


def ligand_sites(system, xyz):
    kind = types(system)
    degree = np.array(list(map(len, system.edges)))
    tail = np.repeat(np.arange(len(kind)), degree)
    head = np.array([j for e in system.edges for j in e], int)
    offset = (np.arange(len(xyz)) * len(kind))[:, None]
    out = axes(xyz.reshape(-1, 3), (tail + offset).ravel(), (head + offset).ravel())
    return kind, degree, out.reshape(xyz.shape)


def evaluate(system, xyz):
    xyz = np.asarray(xyz, float)
    if (
        xyz.ndim != 3
        or xyz.shape[1:] != (len(system.ligand), 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Bad query positions")
    p = receptor(system.protein)
    center, width = system.box
    anchors = np.flatnonzero(
        (p.roles != 3) & np.all(np.abs(p.points - center) <= 0.5 * width + 5.0, axis=1)
    )
    waters = propose(system.protein, p, anchors)
    m, n = xyz.shape[:2]
    if not len(anchors):
        return np.zeros((m, 32))
    key = waters.anchor
    atom = anchors[key]
    priority = p.priority[anchors]
    ion = p.charge[anchors] != 0
    L, degree, out = ligand_sites(system, xyz)
    donor, acceptor = L[:, 2] > 0, L[:, 3] > 0
    polar = donor | acceptor
    suitable = (donor[:, None] & p.acceptors[anchors]) | (
        acceptor[:, None] & p.donors[anchors]
    )
    query = cKDTree(xyz.reshape(-1, 3))
    # Direct polar contacts are evaluated even where no probe survived.
    edges = query.sparse_distance_matrix(
        cKDTree(p.points[anchors]), 4.0, output_type="ndarray"
    )
    i, j, d = edges["i"], edges["j"], edges["v"]
    frame, left = np.divmod(i, n)
    u = unit(p.points[anchors[j]] - xyz[frame, left])
    align = direction(dot(u, out[frame, left]), degree[left])
    align *= direction(-dot(u, p.out[anchors[j]]), p.degree[anchors[j]])
    straight = np.zeros((m, n, len(anchors)))
    straight[frame, left, j] = (
        np.exp(-0.5 * ((d - 2.88) / 0.39) ** 2) * align * suitable[left, j]
    )
    bridge = np.zeros_like(straight)
    short = np.zeros_like(straight)
    short[frame, left, j] = np.maximum(0.0, 2.85 - d)
    network = np.zeros(len(anchors))
    network[key] = waters.extra
    occupied = np.zeros((m, 8))
    if len(key):
        edges = query.sparse_distance_matrix(
            cKDTree(waters.pos), 4.0, output_type="ndarray"
        )
        i, j, d = edges["i"], edges["j"], edges["v"]
        frame, left = np.divmod(i, n)
        margin = d - np.where(polar[left], 2.46, 2.91)
        free = np.ones((m, len(key)), bool)
        free[frame[margin < 0], j[margin < 0]] = False
        # Give the closest ligand atom the displacement. Split exact ties.
        # The direct-bond term below considers all possible partners.
        nearest = np.full((m, len(key)), 4.0)
        np.minimum.at(nearest, (frame, j), d)
        closest = d == nearest[frame, j]
        ties = np.zeros_like(nearest)
        np.add.at(ties, (frame, j), closest)
        overlap = (
            np.exp(-0.5 * (d / 0.88) ** 2)
            * closest
            / np.maximum(1.0, ties[frame, j])
            * (~free[frame, j])
        )
        direct_match = suitable[left, key[j]]
        q = overlap * waters.strength[j]
        for col, mask in enumerate(
            (direct_match, polar[left] & ~direct_match, ~polar[left])
        ):
            np.add.at(occupied[:, col], frame, q * mask)
        displaced = (~free) * waters.strength
        occupied[:, 3] = displaced @ waters.extra
        occupied[:, 4] = displaced @ (1.0 - waters.extra)
        occupied[:, 5] = displaced @ ion[key].astype(float)
        occupied[:, 6] = displaced @ (1.0 - priority[key])
        occupied[:, 7] = np.sum(
            displaced * (1.0 - straight.max(axis=1)[:, key]), axis=1
        )
        # Bridge geometry near tetrahedral around the proposed water oxygen.
        a = unit(xyz[frame, left] - waters.pos[j])
        b = unit(p.points[atom[j]] - waters.pos[j])
        bend = np.exp(-0.5 * ((dot(a, b) + 0.33) / 0.30) ** 2)
        align = direction(-dot(a, out[frame, left]), degree[left])
        raw = (
            np.exp(-0.5 * ((d - 2.85) / 0.34) ** 2)
            * align
            * bend
            * np.sqrt(waters.strength[j])
        )
        # A fixed cost per retained link prevents an arbitrarily weak link
        # from getting credit. This is a dimensionless scoring hypothesis.
        bridge[frame, left, key[j]] = (
            np.maximum(0.0, raw - 0.12) * free[frame, j] * polar[left]
        )
    crowd = p.tree.query_ball_point(xyz, 5.25, return_length=True)
    burial = np.clip((crowd - 1.0) / 10.0, 0.0, 1.0) * polar
    result = np.zeros((m, 32))
    for h in range(m):
        # The independent control sums admissible links, including competitors.
        options = ((straight[h], bridge[h]), compete(straight[h], bridge[h]))
        for count, (dr, br) in enumerate(options):
            combined = np.minimum(1.0, (dr + br).sum(axis=1))
            w = br.sum(axis=0)
            base = 16 * count
            result[h, base : base + 8] = occupied[h]
            result[h, base + 8 : base + 16] = (
                dr.sum(),
                br.sum(),
                np.count_nonzero(br),
                w @ priority,
                w @ ion,
                w @ network,
                np.sum(dr * short[h]),
                np.sum((1.0 - combined) * burial[h]),
            )
    if not np.isfinite(result).all():
        raise ValueError("Invalid bridge terms")
    return result


def measure(system, xyz):
    # A bound on temporary memory independent of the number of stored poses.
    return np.concatenate(
        [evaluate(system, xyz[i : i + 48]) for i in range(0, len(xyz), 48)]
    )
