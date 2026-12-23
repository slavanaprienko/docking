"""A pocket-specific linear contrast fitted with a small dual Gram matrix."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import solve
from .physics import _ligand_spec, _protein_rows, compute


def unit_rows(x):
    x = x.reshape(len(x), -1)
    return x / np.maximum(1.0e-9, np.linalg.norm(x, axis=1, keepdims=True))


def columns(a):
    return np.stack([x for x in a], axis=-1)


def atom_channels(protein, p_types, ligand, types):
    """All blocks use the same ordered receptor. Vector channels transform with it."""
    n = len(protein)
    k, m = ligand.shape[:2]
    xyz = ligand[:, :, :3].reshape(-1, 3)
    idx = cKDTree(protein[:, :3]).sparse_distance_matrix(cKDTree(xyz), 6.65, output_type="ndarray")
    p = idx["i"]
    i = idx["j"]
    r = idx["v"]
    member = i // m
    which = i % m
    key = member * n + p
    li = ligand[member, which]
    pr = protein[p]
    shape = (k, n)

    def total(weight):
        return np.bincount(key, weights=weight, minlength=k * n).reshape(shape)

    def sat(weight):
        return -np.expm1(-total(weight))

    def directed(weight):
        den = np.sqrt(1.0 + total(weight) ** 2)
        return [total(weight * u) / den for u in v.T]

    v = (li[:, :3] - pr[:, :3]) / np.maximum(r[:, None], 1.0e-5)
    gap = r - li[:, 6] - pr[:, 6]
    taper = np.clip((6.65 - r) / 0.9, 0.0, 1.0)
    taper *= taper * (3.0 - 2.0 * taper)
    near = taper * np.exp(-0.5 * np.square((np.clip(gap, -0.40, None) - 0.25) / 0.80))
    cloud = taper * np.exp(-0.5 * np.square((r - 4.7) / 1.25)) * 0.32
    hb0 = taper * np.exp(-0.5 * np.square((r - 2.90) / 0.53))
    ld = np.einsum("ij,ij->i", -v, li[:, 3:6])
    pd = np.einsum("ij,ij->i", v, pr[:, 3:6])
    hb = hb0 * (0.22 + 0.78 * np.clip(0.48 + 0.85 * ld, 0.0, 1.0) * np.clip(0.48 + 0.85 * pd, 0.0, 1.0))
    donor = li[:, 8] * pr[:, 9]
    accept = li[:, 9] * pr[:, 8]
    compatible = np.maximum(donor, accept)
    hbond = hb * compatible
    charge = li[:, 10] * pr[:, 10]
    salt = np.maximum(-charge, 0.0) * np.exp(-0.5 * np.square((r - 3.2) / 1.0))
    hydro = near * li[:, 7] * pr[:, 7]
    aromatic = near * (types[which] == 1)
    conflict = hb0 * (1.0 - compatible) * np.maximum(li[:, 8] * pr[:, 8], li[:, 9] * pr[:, 9])
    unsat = near * (
        (li[:, 7] * np.maximum(pr[:, 8], pr[:, 9])) + (pr[:, 7] * np.maximum(li[:, 8], li[:, 9]))
    )
    steric = np.maximum(-gap - 0.15, 0.0) ** 2
    a = columns([sat(near), sat(cloud), *directed(near)])
    c = columns(
        [
            1.4 * sat(hb * donor),
            1.4 * sat(hb * accept),
            1.5 * sat(salt),
            0.72 * sat(hydro),
            0.56 * sat(aromatic),
            0.80 * sat(aromatic * (p_types[p] == 1)),
            0.6 * sat(conflict),
            0.24 * sat(unsat),
            0.9 * sat(np.maximum(charge, 0.0) * near),
            0.5 * sat(steric),
            0.65 * sat(near * li[:, 8]),
            0.65 * sat(near * li[:, 9]),
            0.9 * sat(near * np.maximum(li[:, 10], 0.0)),
            0.9 * sat(near * np.maximum(-li[:, 10], 0.0)),
            *directed(hbond),
        ]
    )
    return unit_rows(a), unit_rows(c)


def environment(protein, p_types, resids, ligand, types, g):
    density, local = atom_channels(protein, p_types, ligand, types)
    if g.shape != (len(ligand), 890) or not np.isfinite(g).all():
        raise ValueError("Invalid physical features for pocket calibration")
    whole = unit_rows(np.arcsinh(g.astype(float)))
    return [density, local, whole]


def field(receptor, donors, query, *, native, chain):
    """Retain the columns within 7 Å of some training or query pose."""
    protein, p_types, resids, info = _protein_rows(receptor, native=native, chain=chain)
    all_x = np.vstack([item["poses"].reshape(-1, 3) for item in [*donors, query]])
    mask = np.isfinite(cKDTree(all_x).query(protein[:, :3], distance_upper_bound=7.01, workers=1)[0])
    if not mask.any():
        mask[:] = True
    groups = []
    for row in [*donors, query]:
        spec = _ligand_spec(row["ccd"], tuple(row["names"]), native=native)
        lig = spec.rows(row["poses"])
        # Compute global basis with complete protein, as used by independent ranking.
        g = row.get("geom")
        if g is None:
            g = compute(protein, lig, p_types, spec.roles, resids, native=native).astype(np.float16)
        groups.append(environment(protein[mask], p_types[mask], resids[mask], lig, spec.roles, g))
    return groups


def gram(groups):
    out = []
    for j in range(3):
        support = np.vstack([v[j] for v in groups[:-1]])
        test = groups[-1][j]
        out.append(np.vstack([support @ support.T, test @ support.T]))
    return np.stack(out, axis=0)


def contrast(sizes, prior):
    """Dense rectangular operator e(obs) - e(negative), each observation has unit index 0."""
    prior = np.asarray(prior, float)
    prior = prior / prior.sum()
    if len(sizes) != len(prior) or not np.isfinite(prior).all() or np.any(prior <= 0):
        raise ValueError("bad weights")
    fir = np.r_[0, np.cumsum(sizes)[:-1]].astype(int)
    group = []
    neg = []
    weight = []
    for i, (start, n) in enumerate(zip(fir, sizes, strict=True)):
        count = n - 1
        if count <= 0:
            raise ValueError("too few alternatives")
        group.extend([i] * count)
        neg.extend(range(start + 1, start + 1 + count))
        weight.extend([prior[i] / count] * count)
    group = np.asarray(group)
    eye = np.eye(sum(sizes))
    return eye[fir[group]] - eye[neg], np.array(weight), group, eye[fir].T @ prior


def coefficients(kernel, diff, w, penalty=0.12):
    """Fit the weighted ridge problem in the space of donor poses."""
    count = diff.shape[1]
    u = diff * np.sqrt(w)[:, None]
    x = u @ kernel[:count] @ u.T
    x.flat[:: len(x) + 1] += penalty
    return u.T @ solve(x, np.sqrt(w), assume_a="pos", check_finite=True)


def _summary(margins):
    return dict(
        comparisons=len(margins), positive=int((margins > 0.0).sum()), mean=float(np.mean(margins))
    )


def fit(receptor, donors, query, *, native, chain=None):
    """Compare each observed template with its own redocked alternatives.

    Only template rows enter the fit. The query receives the template
    average for the first choice and the fitted score for subsequent ranks.
    """
    groups = field(receptor, donors, query, native=native, chain=chain)
    parts = gram(groups)
    sizes = [len(v[0]) for v in groups[:-1]]
    n = sum(sizes)
    gram_matrix = 0.30 * parts[0] + 0.55 * parts[1] + 0.15 * parts[2]
    diff, w, which, base = contrast(sizes, [v["weight"] for v in donors])
    points = gram_matrix @ coefficients(gram_matrix, diff, w)
    scores = dict(local=points[n:], static=gram_matrix[n:] @ base)
    tests = []
    if len(donors) > 1:
        for left in range(len(donors)):
            take = which != left
            params = coefficients(gram_matrix, diff[take], w[take] / w[take].sum())
            tests.append(_summary(diff[~take] @ (gram_matrix[:n] @ params)))
    if not all(np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Pocket calibration produced non-finite scores")
    return scores, dict(train=_summary(diff @ points[:n]), held_earlier=tests)
