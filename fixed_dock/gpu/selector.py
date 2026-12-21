"""Calibrate the first pick from two H100 shortlists and one CPU shortlist."""

import numpy as np


def evidence(poses, scores):
    """Return log coverage and residual features in broad, grid, CPU order."""
    x = np.asarray(poses, float)
    s = np.asarray(scores, float)
    if (
        x.ndim != 3
        or x.shape[0] != 27
        or not x.shape[1]
        or x.shape[2] != 3
        or s.shape != (27,)
        or not np.isfinite(s).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected three nine-pose lists with finite logits")
    source = np.eye(3).repeat(9, axis=0)
    rank = np.arange(27) % 9
    d2 = np.square(x[:, None] - x[None, :]).sum(-1).mean(-1)
    similarity = np.exp(-0.5 * d2)
    mass = np.exp((s - s.max()) / 2 - rank * np.log(2) / 3)
    support = np.log(np.maximum(similarity @ mass, 1e-100))
    np.fill_diagonal(similarity, 0)
    nearest = similarity.reshape(27, 3, 9).max(axis=2)
    votes = similarity @ source / 9
    z = (s - s.mean()) / max(s.std(), 0.5)
    features = np.column_stack(
        [
            source,
            source * (rank[:, None] / 8),
            source * (rank[:, None] == 0),
            z[:, None] * source,
            z,
            rank / 8,
            rank == 0,
            nearest,
            votes,
            (support - support.mean()) / max(support.std(), 0.5),
        ]
    )
    return support, features


def promote(order, support, features, weights):
    """Promote the most supported candidate and preserve all remaining ranks."""
    order = np.asarray(order)
    if order.dtype.kind not in "iu" or not np.array_equal(
        np.sort(order), np.arange(27)
    ):
        raise ValueError("Expected a permutation of the 27 pose indices")
    score = support + features @ weights
    if score.shape != (27,) or not np.isfinite(score).all():
        raise ValueError("Invalid calibrated scores")
    winner = order[score[order].argmax()]
    return np.r_[winner, order[order != winner]]


def fit(examples):
    """Fit a regularized residual using equally weighted informative cases."""
    from scipy.optimize import minimize
    from scipy.special import expit

    rows = []
    for support, features, hit in examples:
        hit = np.asarray(hit)
        if hit.shape != (27,) or hit.dtype.kind != "b":
            raise ValueError("Expected 27 boolean hit labels")
        i, j = np.where(hit[:, None] & ~hit[None, :])
        if len(i):
            rows.append(
                (
                    features[i] - features[j],
                    support[i] - support[j],
                    np.full(len(i), 1 / len(i)),
                )
            )
    if not rows:
        raise ValueError("No cases with both hits and misses")
    x, b, w = [np.concatenate(col) for col in zip(*rows)]

    def objective(beta):
        margin = x @ beta + b
        return w @ np.logaddexp(0, -margin) + beta @ beta, 2 * beta - x.T @ (
            w * expit(-margin)
        )

    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x
