"""Tabulated radial shells and two receptor context channels."""

import numpy as np
from scipy.spatial import cKDTree


def shells(protein, axes, roles, ligand, types):
    """Return pose x channel x ligand type x receptor type x radial knot."""
    xyz = np.asarray(ligand, dtype=float)
    p = np.asarray(protein, dtype=float)
    axes = np.asarray(axes, float)
    roles, types = np.asarray(roles), np.asarray(types)
    if (
        xyz.ndim != 3
        or xyz.shape[1:] != (len(types), 3)
        or p.shape != (len(roles), 3)
        or axes.shape != p.shape
        or not np.isfinite(axes).all()
        or not len(roles)
        or not len(types)
        or any(
            a.ndim != 1 or a.dtype.kind not in "iu" or a.max() >= 10 or a.min() < 0
            for a in (types, roles)
        )
    ):
        raise ValueError("Invalid atom arrays")
    flat = xyz.reshape(-1, 3)
    tree = cKDTree(p)
    # Count neighbours around each receptor atom using only receptor coordinates.
    burial = np.clip((tree.query_ball_point(p, 5, return_length=True) - 18) / 15, -1, 1)
    pairs = cKDTree(flat).sparse_distance_matrix(tree, 6.5, output_type="ndarray")
    i, j, d = pairs["i"], pairs["j"], pairs["v"]
    direction = np.einsum("ij,ij->i", flat[i] - p[j], axes[j]) / np.maximum(d, 1.0e-6)
    u = np.maximum(0.0, 2 * (d - 2.0))
    lo = np.minimum(8, u.astype(int))
    t = u - lo
    t = t * t * (3 - 2 * t)
    idx = ((i // len(types) * 10 + types[i % len(types)]) * 10 + roles[j]) * 10 + lo
    shape = (len(xyz), 10, 10, 10)

    def hist(v):
        def sums(k, w):
            return np.bincount(k, w, minlength=np.prod(shape)).reshape(shape)

        return (sums(idx, (1 - t) * v) + sums(idx + 1, t * v))[..., :9]

    return np.stack([hist(1.0), hist(direction), hist(burial[j])], axis=1).astype("f")


def evaluate(encoded, poses, weights):
    """Evaluate positive contact evidence in the coordinate frame of encoded."""
    if weights.shape != (3, 10, 10, 9) or not np.isfinite(weights).all():
        raise ValueError("Invalid shell table")
    table = shells(
        encoded.protein[:, :3],
        encoded.protein[:, 3:6],
        encoded.p_types,
        poses,
        encoded.l_types,
    )
    return table.reshape(len(poses), -1) @ weights.ravel()
