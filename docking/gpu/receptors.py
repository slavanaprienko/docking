"""Use predictions on other receptors to rank the local ligand coordinates."""

import numpy as np


def anchors(path):
    """Index unique CA coordinates, assuming conserved chain and residue IDs."""
    import gemmi

    model = gemmi.read_structure(str(path))[0]
    found = {}
    for chain in model:
        for res in chain:
            for atom in res:
                if atom.name == "CA" and atom.element.name == "C":
                    key = (chain.name, str(res.seqid), res.name)
                    found[key] = None if key in found else np.array(list(atom.pos))
    return {k: v for k, v in found.items() if v is not None}


def align(source, target):
    """Return a proper row-vector rigid motion or None for a poor fit."""
    shared = sorted(source.keys() & target.keys())
    if len(shared) < 20:
        return None
    a, b = [np.array([table[k] for k in shared], float) for table in (source, target)]
    if not np.isfinite([a, b]).all():
        raise ValueError("Nonfinite anchors")
    keep = np.ones(len(a), bool)
    for _ in range(10):
        if keep.sum() < max(20, len(a) / 2):
            return None
        ca, cb = a[keep].mean(0), b[keep].mean(0)
        u, s, v = np.linalg.svd((a[keep] - ca).T @ (b[keep] - cb))
        if s[1] < 1e-6:
            return None
        if np.linalg.det(u @ v) < 0:
            u[:, -1] *= -1
        rot = u @ v
        shift = cb - ca @ rot
        good = keep & (np.linalg.norm(a @ rot + shift - b, axis=1) <= 2.5)
        if np.array_equal(keep, good):
            return rot, shift
        keep = good
    return None


def _slate(poses, scores):
    x = np.asarray(poses, float)
    s = np.asarray(scores, float)
    if (
        x.ndim != 3
        or x.shape[0] != 27
        or x.shape[2] != 3
        or not x.shape[1]
        or s.shape != (27,)
        or not np.isfinite(x).all()
        or not np.isfinite(s).all()
    ):
        raise ValueError("Expected three nine-pose lists and finite scores")
    mass = 2 ** (-(np.arange(27) % 9) / 3) * np.exp(0.5 * (s - s.max()))
    return x, mass / mass.sum()


def rerank(poses, scores, peers, *, centroid=False):
    """Rank local poses using aligned (poses, scores) peers in identical atom order."""
    x, mass = _slate(poses, scores)
    kernels = []
    weights = []
    for i, (y, w) in enumerate([(x, mass)] + [_slate(*entry) for entry in peers]):
        if y.shape != x.shape:
            raise ValueError("Inconsistent ligand size")
        a, b = (
            (x.mean(1, keepdims=True), y.mean(1, keepdims=True))
            if centroid and i
            else (x, y)
        )
        kernels.append(
            np.exp(-0.5 * np.square(a[:, None] - b[None, :]).sum(-1).mean(-1))
        )
        weights.append(w / len(peers) if i else w)
    kernel = np.concatenate(kernels, axis=1)
    weights = np.concatenate(weights)
    covered = np.zeros_like(weights)
    priority = np.arange(27).reshape(3, 9).T.ravel()
    order = []
    for _ in priority:
        gains = np.maximum(kernel - covered, 0) @ weights
        gains[order] = -np.inf
        idx = priority[gains[priority].argmax()]
        order.append(idx)
        covered = np.maximum(covered, kernel[idx])
    return np.asarray(order)
