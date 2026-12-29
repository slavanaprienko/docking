"""Fit compact companions to Balance under the original Pleiades exclusions."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import numpy as np

from research.tributary.kit import Training, digest, load, sha, write
from . import almagest, analemma, pleiades
from .samples import require

WIDTH = 358
SLIM = {"planes": np.r_[0, 84:268, 330:358], "physical": np.r_[0:84, 268:358]}
BUDGET = {**{k: len(c) for k, c in SLIM.items()}, "residual": 211}
BALANCE = "response.rings.5.first"
TEACHER = "support.9.soft.0"


def compress(features, legal, balance, teacher, limit=105):
    """Approximate the full energy on the permitted rows using one shared score."""
    require(
        features.shape == (*legal.shape, WIDTH)
        and teacher.shape == (WIDTH,)
        and balance.shape == (330,)
        and np.isfinite(teacher).all()
        and np.isfinite(balance).all()
        and np.isfinite(features).all()
        and np.all(legal[:, 0])
        and 1 <= limit <= 105,
        "Unexpected selector width",
    )
    x = features[legal]
    old = np.r_[balance, np.zeros(WIDTH - len(balance))]
    u = x @ old
    y = x @ teacher
    multiplier = (u @ y) / max(u @ u, 1.0e-8)
    # Rank each possible extra column by its own contribution to the error.
    scale = np.maximum(1.0e-5, np.sqrt(np.mean(x * x, axis=0)))
    add = np.argsort(-np.abs((teacher - multiplier * old) * scale), kind="stable")[
        :limit
    ]
    z = np.column_stack((u, x[:, add] / scale[add]))
    eq = z.T @ z
    eq.flat[:: len(eq) + 1] += 1.0e-5 * len(x)
    fitted = np.linalg.solve(eq, z.T @ y)
    values = fitted[1:] / scale[add]
    approximation = fitted[0] * old
    approximation[add] += values
    require(
        np.allclose(x @ approximation, z @ fitted, atol=1e-8, rtol=1e-8),
        "Unstable projection",
    )
    return dict(
        multiplier=float(fitted[0]),
        columns=add.tolist(),
        beta=values.tolist(),
        error=float(np.sqrt(np.mean((z @ fitted - y) ** 2))),
    )


def expand(key, info, prior):
    ids = np.array(info["columns"], int)
    beta = np.array(info["beta"], float)
    require(
        len(ids) == len(beta) == len(np.unique(ids))
        and ids.min() >= 0
        and ids.max() < WIDTH
        and np.isfinite(beta).all()
        and prior.shape == (330,)
        and np.isfinite(prior).all(),
        "Bad residual coefficients",
    )
    if key == "residual":
        require(
            2 * len(ids) + 1 == BUDGET[key] and np.isfinite(info["multiplier"]),
            "Bad sparse width",
        )
        out = info["multiplier"] * np.r_[prior, np.zeros(WIDTH - len(prior))]
    else:
        require(key in SLIM and np.array_equal(ids, SLIM[key]), "Unrecognized columns")
        out = np.zeros(WIDTH)
    out[ids] += beta
    return out


def fit(features, legal, q, balance, teacher):
    results = {}
    for key, cols in SLIM.items():
        beta, _, _ = pleiades.solve(
            features[:, :, cols], legal, q, np.ones(len(features)), False
        )
        results[key] = dict(columns=cols.tolist(), beta=beta.tolist())
    results["residual"] = compress(features, legal, balance, teacher)
    return results


def setup(t, base):
    x, raw, s, folds, proof = pleiades.setup(t, base)
    reference = almagest.read(base, analemma, s)
    full = almagest.read(base, pleiades, s)
    require(
        full["models"][TEACHER]["source_hash"] == proof["source_hash"],
        "Incorrect end point",
    )
    fits = {}
    for k, (allowed, _) in enumerate(folds, 1):
        a = reference["models"][BALANCE]["weights"][str(k)]
        b = full["models"][TEACHER]["weights"][str(k)]
        require(a["fitting"] == b["train"] == digest(allowed), "Different exclusions")
        fits[k] = np.array(a["beta"]), np.array(b["beta"]), digest(allowed)
    return (
        s,
        x,
        raw,
        fits,
        dict(
            previous=digest(reference),
            teacher=digest(full),
            exclusions=proof,
            source=sha(__file__),
            algorithm=sha(pleiades.__file__),
        ),
    )


def run(kit, base, out):
    start = monotonic()
    with Training(kit) as t:
        s, x, raw, fits, proof = setup(t, base)
        models = {}
        for k, (balance, teacher, stamp) in fits.items():
            train, _ = s.split(k)
            grid = s.grid[train, :9]
            keep, q = pleiades.targets(s.d[grid], s.y[grid], grid >= 0, "soft")
            active = train[keep]
            features, legal = pleiades.design(s, x, raw, active, 9, True)
            check, _, _ = pleiades.solve(
                features, legal, q, np.ones(len(features)), False
            )
            delta = float(abs(check - teacher).max())
            require(delta < 1e-7, f"Cannot recover the original selector {delta}")
            params = fit(features, legal, q, balance, teacher)
            models[str(k)] = dict(
                train=stamp, control=delta, number=len(active), params=params
            )
            print(
                k,
                len(active),
                delta,
                round(params["residual"]["error"], 5),
                round(monotonic() - start, 1),
                flush=True,
            )
    write(out, dict(source=proof, models=models, sealed=digest(models)))


def read(t, base):
    _, _, _, fits, proof = setup(t, base)
    book = load(base / "enceladus.json")
    require(
        book["source"] == proof and book["sealed"] == digest(book["models"]),
        "Unrecognized selectors",
    )
    result = {}
    for k, (prior, teacher, stamp) in fits.items():
        row = book["models"][str(k)]
        require(
            row["train"] == stamp
            and row["control"] < 1e-7
            and set(row["params"]) == set(BUDGET),
            "Missing exclusions",
        )
        result[k] = (
            prior,
            teacher,
            {name: expand(name, m, prior) for name, m in row["params"].items()},
        )
    return result, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
