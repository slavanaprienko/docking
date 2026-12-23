"""Experimental calibration of competing contact and learned pose evidence."""

import numpy as np


def evidence(poses, network, contacts):
    """Return the original log mass and additive calibration features.

    Inputs are ordered source-major, nine candidates per source. The
    network argument includes the tree blend but no contact contribution.
    """
    x = np.asarray(poses, float)
    scores = np.stack([network, contacts], axis=1).astype(float)
    if (
        x.ndim != 3
        or x.shape[0] != 27
        or x.shape[1] < 1
        or x.shape[2] != 3
        or scores.shape != (27, 2)
        or not np.isfinite(x).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected 27 finite poses and two score vectors")
    d2 = np.square(x[:, None] - x[None, :]).sum(-1).mean(-1)
    affinity = np.exp(-d2 / 2)
    z = (scores - scores.mean(0)) / np.maximum(scores.std(0), 0.25)
    neural, contact = z.T
    advantage = contact - neural
    rank = np.arange(27) % 9
    prior = -rank * np.log(2) / 3
    base = scores.sum(1) / 2 + prior
    # Identify a contact score advantage in a sparsely occupied region,
    # a disagreement between scorers, or an unusually concentrated slate.
    support = np.log(affinity.sum(1))
    support -= support.mean()
    corr = (neural * contact).mean()
    relative_spread = np.log((scores[:, 1].std() + 0.25) / (scores[:, 0].std() + 0.25))
    features = np.column_stack(
        (
            neural,
            contact,
            advantage * support,
            advantage * corr,
            advantage * relative_spread,
            advantage * np.abs(advantage) / 2,
            advantage * (prior - prior.mean()),
        )
    )
    return base, features


def adjust(poses, network, contacts, weights):
    """Calibrate the logits for portfolio.merge, which divides scores by two."""
    _, features = evidence(poses, network, contacts)
    w = np.asarray(weights, float)
    if w.shape != (7,) or not np.isfinite(w).all():
        raise ValueError("Expected seven finite coefficients")
    return np.asarray(network, float) + np.asarray(contacts, float) + 2 * (features @ w)


def fit(examples, *, adaptive=True, balance=False):
    """Fit a correction to the rank-weighted log mass, optionally balancing hit-count strata."""
    from scipy.optimize import minimize
    from scipy.special import expit

    rows = []
    strata = []
    for base, features, hit in examples:
        mask = np.asarray(hit)
        if mask.shape != (27,) or mask.dtype.kind != "b":
            raise ValueError("Expected 27 boolean hits")
        i, j = np.where(mask[:, None] & ~mask[None, :])
        if len(i):
            strata.append(np.searchsorted([1, 4], mask.sum()))
            rows.append(
                (
                    base[i] - base[j],
                    features[i] - features[j],
                    np.full(len(i), 1 / len(i)),
                )
            )
    if not rows:
        raise ValueError("No training pairs")
    offset, x, mass = [np.concatenate(items) for items in zip(*rows)]
    if balance:
        counts = np.bincount(strata)
        mass = np.concatenate([r[2] / counts[s] for r, s in zip(rows, strata)])
    mass /= mass.sum()
    if not adaptive:
        x = x[:, :2]

    def objective(w):
        margin = offset + x @ w
        return mass @ np.logaddexp(0, -margin) + 0.04 * (w @ w), 0.08 * w - x.T @ (
            mass * expit(-margin)
        )

    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return np.pad(result.x, (0, 7 - len(result.x)))


def shortlist(winner, contacts, poses=None):
    """Retain the consensus winner, then use unmodified contact order."""
    values = np.asarray(contacts, float)
    if (
        values.shape != (27,)
        or not np.isfinite(values).all()
        or not isinstance(winner, (int, np.integer))
        or not 0 <= winner < 27
    ):
        raise ValueError("Expected a valid winner and 27 contact scores")
    ranked = np.argsort(-values, kind="stable")
    order = np.r_[winner, ranked[ranked != winner]]
    if poses is None:
        return order
    x = np.asarray(poses)
    if (
        x.ndim != 3
        or x.shape[0] != 27
        or x.shape[1] < 1
        or x.shape[2] != 3
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected 27 finite candidate coordinates")
    _, first = np.unique(x[order], axis=0, return_index=True)
    return order[np.sort(first)]
