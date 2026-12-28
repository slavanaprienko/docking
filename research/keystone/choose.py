"""Linear selectors fitted on nested placements. No learning occurs in prediction."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import expit

BASE = 679
SUPPORT = "vote.log_weight.2.5.1.05"
SIMPLE = (
    SUPPORT,
    "vote.log_weight.0.1.05",
    "vote.score",
    "vote.relative",
    "vote.log_weight.2.5.0.75",
    "vote.log_weight.2.5.1.7",
    "vote.rank",
    "move.strain",
    "move.rescored_total",
    "move.repel.max",
    "move.gap",
    "move.residual.rms",
    "move.total.rms",
)
SETTING = (
    "after.pose.box_offset",
    "after.pose.offset_sq",
    "after.pose.wall",
    "after.pose.radius",
    "after.pose.inner",
    "after.pose.outer",
    "after.contact.strongest_clash",
    "after.contact.vdw",
    "after.contact.metal",
    "after.contact.hb",
    "after.contact.lipophilic",
    "after.intra.hbond",
    "after.site.n_contact",
    "after.site.n_buried",
    "after.site.depth_max",
    "after.site.n_hbond",
)
COARSE = (
    "polar.directed",
    "polar.strong",
    "polar.free_site",
    "polar.ligand_unique",
    "polar.ligand_unhappy",
    "polar.protein_hidden",
    "polar.dispersion",
    "polar.electrostatic",
    "polar.main",
    "polar.nonpolar",
    "response.adjustment",
    "response.hb_cost",
    "response.gain",
    "response.flexible",
    "response.robust",
    "response.relief",
    "response.variation",
    "response.stable",
)


@dataclass(frozen=True)
class Trial:
    block: str
    how: str
    penalty: float
    limit: int = 5
    balance: float = 0.5
    bias: float = 0.0
    cap: int = 999


def define(names, block):
    if block == "thin":
        return SIMPLE
    if block == "coarse":
        return SIMPLE + COARSE
    keys = {
        "fixed": ("polar.",),
        "induced": ("polar.", "response."),
        "flex": ("response.",),
        "full": ("polar.", "response.", "parts.", "move.", "vote."),
        "context": ("polar.", "response.", "move."),
    }
    if block == "simple":
        return SIMPLE + SETTING
    if block not in keys:
        raise ValueError(block)
    anchor = SIMPLE + SETTING if block in ("context", "full") else SIMPLE
    return tuple(
        dict.fromkeys([*anchor, *(k for k in names if k.startswith(keys[block]))])
    )


def packed(b, records, limit):
    lengths = np.minimum(b.size[records], limit)
    starts = np.cumsum(np.r_[0, lengths[:-1]])
    which = np.repeat(np.arange(len(records)), lengths)
    ordinal = np.arange(len(which)) - starts[which]
    return b.start[records][which] + ordinal, starts, lengths, which, ordinal


def differences(b, records, trial, terms):
    if (
        trial.cap not in (999, 2000)
        or BASE + len(terms) + 1 > trial.cap
        or len(set(terms)) != len(terms)
    ):
        raise ValueError("Coefficient cap")
    ids, starts, sizes, which, num = packed(b, records, trial.limit)
    v = b.x[np.ix_(ids, b.columns(terms))].astype(float)
    x = np.column_stack([num != 0, v - v[starts[which]]])
    if not np.isfinite(x).all():
        raise ValueError("Invalid contrasts")
    return ids, starts, sizes, which, num, x


def prob(z, starts, which):
    peak = np.maximum.reduceat(z, starts)
    u = np.exp(z - peak[which])
    sums = np.add.reduceat(u, starts)
    return u / sums[which], peak + np.log(sums)


def listwise(x, starts, sizes, which, d, w, penalty, kind):
    quality = (d <= 2.0) * 0.65 + 0.35 * np.exp(-0.5 * (d / 1.3) ** 2)
    if kind == "ridge":
        means = np.add.reduceat(x, starts) / sizes[:, None]
        centered = x - means[which]
        y = quality - (np.add.reduceat(quality, starts) / sizes)[which]
        s = w / np.sum(w)
        v = (s / sizes)[which]
        q = centered.T * v
        return solve(q @ centered + np.diag(penalty), q @ y, assume_a="pos")
    if kind == "inside":
        quality = (d <= 2.0).astype(float)
    elif kind == "smooth":
        quality = 0.15 * quality + np.exp(-0.5 * (d / 1.45) ** 2) * (
            1.0 + 2.0 * (d <= 2.0)
        )
    else:
        raise ValueError("Unknown objective")
    total = np.add.reduceat(quality, starts)
    weights = w * (total > 0)
    weights /= weights.sum()
    targets = quality / np.maximum(1e-9, total[which])

    def objective(beta):
        z = x @ beta
        p, logz = prob(z, starts, which)
        val = (
            weights @ logz - (targets * weights[which]) @ z + 0.5 * penalty @ (beta**2)
        )
        grad = x.T @ ((p - targets) * weights[which]) + penalty * beta
        return val, grad

    fit = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=300, gtol=1.0e-8, ftol=1.0e-11),
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def logistic(x, y, w, penalty):
    if not (len(w) > 0 and np.any(y == 1) and np.any(y == 0) and np.all(w > 0.0)):
        raise ValueError("No useful comparisons")
    w = w / w.sum()
    beta = np.zeros(x.shape[1])
    for _ in range(65):
        h = expit(x @ beta)
        grad = x.T @ (w * (h - y)) + penalty * beta
        if np.max(np.abs(grad)) < 1.0e-8:
            return beta
        weight = w * h * (1.0 - h)
        step = solve((x.T * weight) @ x + np.diag(penalty), grad, assume_a="pos")
        beta -= step
    raise RuntimeError("Logistic fit did not converge")


def fit(b, records, trial, terms):
    ids, starts, sizes, which, num, x = differences(b, records, trial, terms)
    raw = b.labels[ids]
    clear = b.x[ids, b.names.index("move.gap")] >= 0.75
    d = np.where(clear, raw, np.maximum(3.0, raw))
    w = b.weight[b.case[records]] ** trial.balance
    w = w / np.mean(w)
    # Scale the penalty using only the permitted fitting examples.
    amount = (w / sizes)[which]
    scale = np.sqrt(np.maximum(1.0e-6, (amount / amount.sum()) @ (x * x)))
    scale[0] = 1.0
    x /= scale
    penalty = np.full(x.shape[1], trial.penalty)
    penalty[0] = 0.15 * trial.penalty
    for j, k in enumerate(terms, 1):
        if k == SUPPORT:
            penalty[j] *= 0.1
    if trial.how in ("duel", "pair"):
        winner = (d <= 2.0).astype(int)
        y = winner - winner[starts[which]]
        weights = w[which] / np.maximum(1, num)
        if trial.how == "pair":
            # Every plausible pair within the same example, weighted so that
            # many low-quality alternatives do not dominate the likelihood.
            low, high = np.triu_indices(trial.limit, 1)
            row, a = np.nonzero(high[None, :] < sizes[:, None])
            left = starts[row] + low[a]
            right = starts[row] + high[a]
            x = x[right] - x[left]
            y = winner[right] - winner[left]
            weights = w[row] / np.maximum(1, sizes[row] - 1)
        take = y != 0
        beta = logistic(x[take], (y[take] > 0).astype(float), weights[take], penalty)
    else:
        beta = listwise(x, starts, sizes, which, d, w, penalty, trial.how)
    coef = beta / scale
    if not np.isfinite(coef).all():
        raise ValueError("Invalid coefficients")
    return coef


def choose(b, records, trial, terms, coef):
    _, starts, _, which, _, x = differences(b, records, trial, terms)
    z = x @ coef
    z[starts] += trial.bias
    peak = np.maximum.reduceat(z, starts)
    best = np.minimum.reduceat(
        np.where(z == peak[which], np.arange(len(z)), len(z)), starts
    )
    if np.any(best >= len(z)):
        raise ValueError("Invalid winner")
    return best - starts


def exercise(t, b, trial, terms=None):
    if terms is None:
        terms = define(b.names, trial.block)
    choices = np.full(len(t.ids), -1, int)
    models = {}
    for k in range(1, 6):
        train, check = b.fitting(t, k)
        coefs = fit(b, train, trial, terms)
        at = b.case[check]
        if np.any(choices[at] != -1):
            raise ValueError("Duplicate check examples")
        choices[at] = choose(b, check, trial, terms, coefs)
        models[str(k)] = dict(zip(["switch", *terms], coefs.tolist(), strict=True))
    if (choices < 0).any():
        raise ValueError("Missing prediction")
    return choices, models
