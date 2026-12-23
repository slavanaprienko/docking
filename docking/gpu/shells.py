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


def field(encoded, center, radius, n, weights):
    """Tabulate the learned contact score once per pocket for grid search.

    Build sparse point-atom contacts on the host. The result stores every
    ligand type in z,y,x order for trilinear interpolation on the device.
    """
    p = np.asarray(encoded.protein, dtype=float)
    types = np.asarray(encoded.p_types)
    weights = np.asarray(weights, dtype=float)
    if (
        weights.shape != (3, 10, 10, 9)
        or not np.isfinite(weights).all()
        or types.shape != (len(p),)
        or types.dtype.kind not in "iu"
        or not len(p)
        or types.min() < 0
        or types.max() >= 10
    ):
        raise ValueError("Invalid pocket or shell table")
    xyz = p[:, :3]
    tree = cKDTree(xyz)
    burial = np.clip(
        (tree.query_ball_point(xyz, 5, return_length=True) - 18) / 15, -1, 1
    )
    axis = np.linspace(-radius, radius, n)
    points = (
        np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)[
            :, ::-1
        ]
        + center
    )
    # The terminal knot at 6.5 A has zero weight.
    table = (
        np.pad(weights, ((0, 0), (0, 0), (0, 0), (0, 1)))
        .transpose(2, 3, 0, 1)
        .reshape(100, 3, 10)
    )
    result = np.empty((len(points), 10), np.float32)
    for start in range(0, len(points), 4096):
        batch = points[start : start + 4096]
        pairs = cKDTree(batch).sparse_distance_matrix(tree, 6.5, output_type="ndarray")
        i, j, d = pairs["i"], pairs["j"], pairs["v"]
        direction = np.einsum("ij,ij->i", batch[i] - xyz[j], p[j, 3:6]) / np.maximum(
            d, 1.0e-6
        )
        u = np.maximum(0.0, 2 * (d - 2.0))
        lo = np.minimum(8, u.astype(int))
        t = u - lo
        t = t * t * (3 - 2 * t)
        ix = i * 100 + types[j].astype(int) * 10 + lo

        def accumulate(v):
            return (
                np.bincount(ix, v * (1 - t), minlength=len(batch) * 100)
                + np.bincount(ix + 1, v * t, minlength=len(batch) * 100)
            ).reshape(len(batch), 100)

        result[start : start + len(batch)] = sum(
            accumulate(v) @ table[:, k, :]
            for k, v in enumerate((1.0, direction, burial[j]))
        )
    return np.ascontiguousarray(result.T).reshape(10, n, n, n)
