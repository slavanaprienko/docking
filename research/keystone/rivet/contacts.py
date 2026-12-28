"""Compare the same candidate interactions with and without protein-site reuse.

Only the input protein and the current query are available. A site is an atom
with an allowed direction cone, not an experimental contact point. All values
are dimensionless proxies except the span, which is a squared distance.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from docking.tributary.chemistry import K
from docking.keystone.sites import types

ROLES = ("donor", "acceptor", "charged", "apolar")
NAMES = (
    *("matched." + k for k in ROLES),
    *("unused." + k for k in ROLES),
    "angular_cost",
    "competition",
    "span",
    "margin",
    *("turn." + k for k in ROLES),
)


def unit(x):
    return x / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))


def axes(points, tails, heads):
    outward = np.zeros_like(points)
    np.add.at(outward, tails, unit(points[tails] - points[heads]))
    return unit(outward)


@dataclass
class Pocket:
    points: np.ndarray
    tree: cKDTree
    out: np.ndarray
    degree: np.ndarray
    donors: np.ndarray
    acceptors: np.ndarray
    charge: np.ndarray
    roles: np.ndarray
    priority: np.ndarray


def receptor(protein):
    """Construct directions, types and steric depth once without any ligand."""
    pos = np.asarray(protein[:, :3], float)
    k = protein[:, 3].astype(int)
    group = protein[:, 6].astype(int)
    main = protein[:, 5] != 0
    carbonyl, nitrogen = k == K["Cp"], np.isin(k, [K["NH"], K["N"]])
    tree = cKDTree(pos)
    i, j = tree.query_pairs(2.02, output_type="ndarray").T
    d = np.linalg.norm(pos[i] - pos[j], axis=1)
    peptide = (
        main[i] & main[j] & ((carbonyl[i] & nitrogen[j]) | (nitrogen[i] & carbonyl[j]))
    )
    bonds = (
        (d > 0.80)
        & (k[i] != K["M"])
        & (k[j] != K["M"])
        & (
            (
                (group[i] == group[j])
                & (d < np.where((k[i] == K["S"]) | (k[j] == K["S"]), 2.02, 1.88))
            )
            | (peptide & (d < 1.61))
        )
    )
    tails = np.r_[i[bonds], j[bonds]]
    heads = np.r_[j[bonds], i[bonds]]
    out = axes(pos, tails, heads)
    degree = np.bincount(tails, minlength=len(k))
    donor = np.isin(k, [K[s] for s in ("NH", "N+", "OH", "NHx")])
    acceptor = np.isin(k, [K[s] for s in ("Na", "NHx", "OH", "O", "O-")])
    charge = (k == K["N+"]).astype(int) - (k == K["O-"])
    apolar = np.isin(k, [K["C"], K["ar"]])
    role = np.select([charge != 0, donor, acceptor, apolar], [2, 0, 1, 3], default=-1)
    # Local packing around a protein atom, before ligand placement.
    near = tree.query_ball_point(pos, 6.0, return_length=True)
    priority = 0.45 + 0.55 * np.clip((near - 6.0) / 34.0, 0.0, 1.0)
    keep = role >= 0
    return Pocket(
        pos[keep],
        cKDTree(pos[keep]),
        out[keep],
        degree[keep],
        donor[keep],
        acceptor[keep],
        charge[keep],
        role[keep],
        priority[keep],
    )


def direction(dots, degree):
    """Broad envelope for a single heavy neighbor, bisector for two or more."""
    favoured = np.where(degree == 1, 0.50, 1.0)
    width = np.where(degree == 1, 0.43, 0.34)
    return np.where(degree == 0, 0.65, np.exp(-0.5 * ((dots - favoured) / width) ** 2))


def assign(w):
    """Maximum weight partial match. Missing edges have zero reward."""
    if w.ndim != 2 or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("Expected nonnegative finite contact weights")
    if not w.size:
        return (np.array([], int),) * 4
    col = w.argmax(axis=1)
    rows = np.flatnonzero(w[np.arange(len(w)), col] > 0)
    a, b = linear_sum_assignment(w, maximize=True)
    ok = w[a, b] > 0
    return rows, col[rows], a[ok], b[ok]


def features(xyz, ligand, rec, classes, depth, potential, directed, turn):
    """Two 16-term blocks. All edges are unique and indexed in a local matrix."""
    w = np.zeros((ligand.max() + 1, len(classes)))
    w[ligand, rec] = directed
    raw = np.zeros_like(w)
    raw[ligand, rec] = potential
    var = np.zeros_like(w)
    var[ligand, rec] = turn
    i, j, a, b = assign(w)
    # Best remaining partner for each row after deleting that row's edge.
    order = np.partition(np.column_stack((w, np.zeros(len(w)))), -2, axis=1)
    best = np.maximum(order[:, -1], order[:, -2])
    runner = np.minimum(order[:, -1], order[:, -2])

    def one(left, right, unique):
        scores = w[left, right]
        filled = np.zeros(len(classes))
        np.maximum.at(filled, right, scores)

        def totals(k, x):
            return np.bincount(k, weights=x, minlength=4).astype(float)

        matched = totals(classes[right], scores)
        unused = totals(classes, depth * (1 - np.minimum(1.0, filled)))
        angular = (raw[left, right] - scores).sum()
        # For unique matches, count the total reward sacrificed by resolving
        # conflicts. In the reusable control, count the multiply claimed reward.
        competition = (
            best.sum() - scores.sum() if unique else scores.sum() - filled.sum()
        )
        center = scores @ xyz[left] / max(1.0e-9, scores.sum())
        span = (
            scores
            @ np.sum((xyz[left] - center) ** 2, axis=1)
            / max(1.0e-9, scores.sum())
        )
        rival = np.where(scores < best[left], best[left], runner[left])
        margin = (scores - rival).sum()
        turn_cost = totals(classes[right], var[left, right])
        return np.r_[matched, unused, angular, competition, span, margin, turn_cost]

    return np.r_[one(i, j, False), one(a, b, True)]


def measure(system, xyz):
    """Compute contact contrasts for independent orientations of one query."""
    xyz = np.asarray(xyz, float)
    if (
        xyz.ndim != 3
        or xyz.shape[1:] != (len(system.ligand), 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Bad positions")
    p = receptor(system.protein)
    L = types(system)
    charge = np.array([a.GetFormalCharge() for a in system.mol.GetAtoms()])
    lip = np.isin(L[:, 0], [K[s] for s in ("C", "ar", "X", "F")])
    degree = np.array(list(map(len, system.edges)))
    tail = np.repeat(np.arange(len(L)), degree)
    head = np.array([j for e in system.edges for j in e], int)
    xyzf = xyz.reshape(-1, 3)
    starts = (np.arange(len(xyz)) * len(L))[:, None]
    out = axes(xyzf, (tail + starts).ravel(), (head + starts).ravel())
    # Restrict the map to sites that could touch this particular orientation.
    pairs = cKDTree(xyzf).sparse_distance_matrix(p.tree, 5.6, output_type="ndarray")
    result = np.zeros((len(xyz), 32))
    if not len(pairs):
        return result
    row, site, dist = pairs["i"], pairs["j"], pairs["v"]
    m, idx = np.divmod(row, len(L))
    u = (p.points[site] - xyzf[row]) / np.maximum(0.001, dist)[:, None]
    ligand_angle = direction(np.einsum("ij,ij->i", u, out[row]), degree[idx])
    receptor_angle = direction(-np.einsum("ij,ij->i", u, p.out[site]), p.degree[site])
    polar = ((L[idx, 2] > 0) & p.acceptors[site]) | ((L[idx, 3] > 0) & p.donors[site])
    ionic = charge[idx] * p.charge[site] < 0
    oil = lip[idx] & (p.roles[site] == 3)
    active = (polar | ionic | oil) & (dist > 1.3)
    ideal = np.where(oil, 3.85, np.where(ionic, 3.1, 2.9))
    width = np.where(oil, 0.61, np.where(ionic, 0.54, 0.40))
    residual = (dist - ideal) / width
    peak = active * p.priority[site]
    angle = np.where(oil, 1.0, ligand_angle * receptor_angle)
    angle = np.where(ionic, 0.65 + 0.35 * angle, angle)
    raw = peak * np.exp(-0.5 * residual**2)
    value = raw * angle
    # First-order distance variance over isotropic small rotations about the
    # ligand centroid, with angular compatibility held fixed.
    arm = xyzf[row] - xyz.mean(axis=1)[m]
    lever = np.linalg.norm(np.cross(arm, u), axis=1)
    delta = np.deg2rad(10.0) * lever / (np.sqrt(3.0) * width)
    perturbed = 0.5 * (
        np.exp(-0.5 * (residual + delta) ** 2) + np.exp(-0.5 * (residual - delta) ** 2)
    )
    change = value - peak * angle * perturbed
    cover = np.clip((5.6 - dist) / 1.85, 0.0, 1.0) * p.priority[site]
    # Sorting yields deterministic tie breaking regardless of tree traversal.
    order = np.lexsort((site, idx, m))
    sizes = np.bincount(m, minlength=len(xyz))
    off = 0
    for frame, n in enumerate(sizes):
        if not n:
            continue
        take = order[off : off + n]
        off += n
        sites, local = np.unique(site[take], return_inverse=True)
        contact = np.zeros(len(sites))
        np.maximum.at(contact, local, cover[take])
        result[frame] = features(
            xyz[frame],
            idx[take],
            local,
            p.roles[sites],
            contact,
            raw[take],
            value[take],
            change[take],
        )
    if not np.isfinite(result).all():
        raise ValueError("Bad site assignments")
    return result
