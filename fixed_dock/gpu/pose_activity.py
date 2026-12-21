"""Experimental comparison of selected and displaced pose sets for screening."""

import numpy as np
from scipy.special import logsumexp, softmax, expit
from scipy.optimize import minimize


def pool(shell, network, contacts, atom_count):
    """Pool equal-sized slates independently using combined pose scores."""
    shell = np.asarray(shell, float)
    network = np.asarray(network, float)
    x = np.asarray(contacts)
    if (
        atom_count < 1
        or shell.ndim != 1
        or len(shell) < 2
        or len(shell) % 2
        or network.shape != shell.shape
        or x.ndim != 2
        or len(x) != len(shell)
        or not all(np.isfinite(v).all() for v in (shell, network, x))
    ):
        raise ValueError("Expected two complete finite slates")
    logits = (shell + network).reshape(2, -1)
    return (
        np.einsum(
            "ij,ijk->ik", softmax(logits, axis=1), x.reshape(2, logits.shape[1], -1)
        )
        / atom_count
    )


def margins(shell, network):
    """Return total evidence contrast and controls, each row a compound."""
    a, b = np.asarray(shell, float), np.asarray(network, float)
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[1] < 2
        or a.shape[1] % 2
        or not len(a)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Inconsistent pose scores")
    result = {}
    for name, x in [("shell", a), ("contest", b), ("combined", a + b)]:
        v = logsumexp(x.reshape(len(a), 2, -1), axis=2)
        result[name] = v[:, 0] - v[:, 1]
    result["displaced"] = v[:, 1]
    return result


def paired_score(training, library, *, displaced=False):
    """Fit logistic preferences on matched active-inactive pairs, then score."""
    pairs = np.asarray(training, float)
    test = np.asarray(library, float)
    if (
        pairs.ndim != 4
        or pairs.shape[1:3] != (2, 2)
        or len(pairs) < 8
        or test.ndim != 3
        or test.shape[1:] != pairs.shape[2:]
        or not np.isfinite(pairs).all()
        or not np.isfinite(test).all()
    ):
        raise ValueError(
            "Expected eight or more complete pairs and aligned test features"
        )

    def unit(x):
        v = x[..., 1, :] if displaced else x[..., 0, :] - x[..., 1, :]
        return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))

    features = unit(pairs)
    diff = features[:, 0] - features[:, 1]

    def objective(w):
        z = diff @ w
        return np.logaddexp(0, -z).sum() + 0.05 * (w @ w), 0.1 * w - diff.T @ expit(-z)

    fit = minimize(objective, np.zeros(diff.shape[1]), method="L-BFGS-B", jac=True)
    if not fit.success:
        raise RuntimeError(fit.message)
    return unit(test) @ fit.x


def adjust(order, ids, indices, score):
    """Change only the occupied slots of scored library entries."""
    order = np.asarray(order)
    ids = np.asarray(ids)
    loc = np.asarray(indices)
    v = np.asarray(score, float)
    if (
        order.ndim != 1
        or order.dtype.kind not in "iu"
        or ids.shape != order.shape
        or not np.array_equal(np.sort(order), np.arange(len(order)))
        or loc.ndim != 1
        or loc.dtype.kind not in "iu"
        or len(np.unique(loc)) != len(loc)
        or v.shape != loc.shape
        or not np.isfinite(v).all()
        or np.any(loc < 0)
        or np.any(loc >= len(ids))
    ):
        raise ValueError("Invalid order, slots or scores")
    out = order.copy()
    if not len(loc):
        return out
    rank = np.argsort(order)[loc]
    adjusted = -np.log1p(rank) + 0.35 * np.clip(
        (v - v.mean()) / max(0.02, v.std()), -2.5, 2.5
    )
    out[np.sort(rank)] = loc[np.lexsort((ids[loc], -adjusted))]
    return out


def score_slates(encoded, ccd, ranker, weights, selected, displaced):
    """Extract research features for one paired set in receptor coordinates.

    Supply equally many selected and displaced poses in encoded atom order.
    Return per-pose logits and two pooled contact vectors. No assay labels
    or archive ranks enter this calculation.
    """
    from .ranking import features
    from .shells import shells

    a, b = np.asarray(selected, float), np.asarray(displaced, float)
    if (
        a.shape != b.shape
        or a.ndim != 3
        or not len(a)
        or a.shape[1:] != (len(encoded.names), 3)
    ):
        raise ValueError("Expected equally sized slates in encoded atom order")
    x = np.concatenate([a, b])
    if weights.shape != (3, 10, 10, 9) or not np.isfinite(weights).all():
        raise ValueError("Invalid contact weights")
    p = encoded.protein
    h = shells(p[:, :3], p[:, 3:6], encoded.p_types, x, encoded.l_types).reshape(
        len(x), -1
    )
    s = h @ weights.ravel()
    net = ranker.scores(features(encoded, ccd, x), prior=0)
    return dict(
        shell=s, net=net, pooled=pool(s, net, h, len(encoded.names)).astype("f")
    )
