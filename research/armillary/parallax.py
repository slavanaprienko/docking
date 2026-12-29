"""Parallax. Estimate the conditional probability of a successful pose set.

The positive-set likelihood pays for probability assigned to *any* correct
alternative in a case. A normalized target baseline rewards spreading mass
among the alternatives. Copies with the same unadjusted pose split one prior.
No outcome contributes to a deployed coefficient for its own training fold.
"""

import argparse
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.optimize import minimize
from research.tributary.kit import Training, digest, load
from . import bezel, sextant, sundial
from .samples import require


def stats(z, start, which):
    maximum = np.maximum.reduceat(z, start)
    w = np.exp(z - maximum[which])
    total = np.add.reduceat(w, start)
    return w / total[which], maximum + np.log(total)


def likelihood(z, start, which, w, positive, target, fraction):
    p, logz = stats(z, start, which)
    q, logk = stats(np.where(positive, z, -np.inf), start, which)
    grad = (p - ((1.0 - fraction) * target + fraction * q)) * w[which]
    loss = (
        logz - (1.0 - fraction) * np.add.reduceat(z * target, start) - fraction * logk
    )
    return float(w @ loss), grad


def design(s, rows, slots, fields):
    g = s.grid[rows, :slots]
    mask = g >= 0
    i, j = np.nonzero(mask)
    ids = g[mask]
    start = np.cumsum(np.r_[0, mask.sum(1)[:-1]])
    x = s.x[np.ix_(ids, fields)].astype(float)
    x -= x[start[i]]
    x = np.column_stack((j > 0, x))
    raw = s.raw[np.maximum(g, 0)]
    copies = ((raw[i] == s.raw[ids, None]) & mask[i]).sum(1)
    return x, ids, start, i, j, -np.log(copies)


def fit(s, rows, slots, fields, penalty):
    g = s.grid[rows, :slots]
    require(np.all(s.y[g[g >= 0]] >= 0), "Tried to fit a check record")
    good = ((g >= 0) & (s.y[np.maximum(g, 0)] == 1)).any(1)
    r = rows[good]
    x, idx, start, which, _, prior = design(s, r, slots, fields)
    positive = s.y[idx] == 1
    w = np.sqrt(s.weight[r])
    w /= w.sum()
    target = positive * np.exp(prior)
    target /= np.add.reduceat(target, start)[which]
    unit = w[which] / np.bincount(which)[which]
    rms = np.sqrt(np.maximum(1.0e-6, unit @ (x * x)))
    rms[0] = 1.0
    x /= rms
    ridge = np.full(x.shape[1], penalty)
    ridge[0] *= 0.15
    ridge[1:][fields == 0] *= 0.10
    # In the unregularized coordinates these logistic fits can require
    # hundreds of almost parallel updates. Whiten by the within-list covariance.
    h = x.T @ (unit[:, None] * x) + np.diag(ridge)
    from scipy.linalg import solve_triangular

    transform = solve_triangular(np.linalg.cholesky(h).T, np.eye(len(ridge)))
    kernel = x @ transform
    regular = transform.T @ (ridge[:, None] * transform)
    beta = np.zeros(len(ridge))
    for mode, frac in (("equal", 0.0), ("set", 1.0)):

        def fn(v):
            loss, grad = likelihood(
                kernel @ v + prior, start, which, w, positive, target, frac
            )
            cost = regular @ v
            return loss + 0.5 * v @ cost, kernel.T @ grad + cost

        ret = minimize(
            fn,
            beta,
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=200, ftol=1e-10, gtol=2e-7),
        )
        require(ret.success and np.isfinite(ret.x).all(), "Failed listwise fit")
        beta = ret.x
        yield mode, transform @ beta / rms


def trials(ctrl):
    cols = bezel.fields(ctrl)
    sites = (
        np.arange(0, sextant.SITES)
        .reshape(-1, len(sextant.FIELDS))[:, [1, 3, 4, 9]]
        .ravel()
    )
    base = cols["original"]
    polar = np.r_[base, 955 + sites]
    blend = np.r_[polar, cols["alt"]]
    for name, n, ix in (
        ("margin", 5, cols["margins"]),
        ("classic", 5, base),
        ("sites", 5, polar),
        ("sites", 9, polar),
        ("blend", 17, blend),
        ("full", 17, np.r_[cols["mixture"], 955 + np.arange(sextant.WIDTH)]),
    ):
        for p in (0.012, 0.10):
            yield name, n, ix, p


def run(kit, base, cache, out):
    with Training(kit) as t:
        s = sundial.read(t, cache)
        ctrl = load(base / "ephemeris/control.json")
        require(
            digest(ctrl) == load(base / "azimuth/manifest.json")["control"],
            "Wrong model",
        )
        stamp = digest(load(base / "sextant/index.json"))
        probe = sextant.read(s, base / "sextant")
        require(s.x.shape[1] == 955, "Changed source layout")
        s = replace(s, x=np.column_stack((s.x, probe)))
        picks = {}
        models = {}
        for name, slots, fields, p in trials(ctrl):
            count = 306 + (3 if slots > 9 else 1) * 609 + len(fields) + 1
            require(
                count + 84 <= 4096 and len(np.unique(fields)) == len(fields),
                "Budget error",
            )
            z = {k: np.full((len(t.ids), slots), np.nan) for k in ("equal", "set")}
            coeff = {k: {} for k in z}
            for k in range(1, 6):
                a, b = s.split(k)
                x, _, _, i, j, _ = design(s, b, slots, fields)
                for kind, beta in fit(s, a, slots, fields, p):
                    coeff[kind][str(k)] = beta.tolist()
                    z[kind][s.case[b[i]], j] = x @ beta
            for kind, q in z.items():
                require(
                    np.array_equal(np.isfinite(q), s.grid[s.check, :slots] >= 0),
                    "Missing listwise outcome",
                )
                q[np.isnan(q)] = -np.inf
                chosen = q.argmax(1)
                label = f"{name}.{slots}.{kind}.{p:g}"
                picks[label] = chosen
                models[label] = dict(
                    count=count, columns=fields.tolist(), folds=coeff[kind], probe=stamp
                )
                control = s.choice[s.check]
                idx = np.arange(len(t.ids))
                rule = q[idx, chosen] - q[idx, control] > 0.75
                picks[label + ".hold"] = np.where(rule, chosen, control)
                models[label + ".hold"] = dict(
                    count=count + 84, base=label, margin=0.75
                )
                print(label, count, int(sum(chosen != control)), flush=True)
        sundial.save(out, s, __file__, models, picks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "cache", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
