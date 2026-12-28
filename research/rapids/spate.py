"""Re-estimate the energy on the alternatives it has trouble separating.

Each fit builds its own seed score from scratch. An example never weights
another round using its check-fold prediction. The final dot product still
has just 373 coefficients. Diagnostics here use the registered RMSD only.
"""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from research.tributary import flint, training
from research.tributary.kit import Training, digest, sha, write
from research.tributary.labels import summary
from . import current, loom


def hard_case(x, target, importance, beta, k=32):
    z = x @ beta
    top = np.argsort(-z, kind="stable")[:k]
    # Include difficult positive examples even if the first fit missed them.
    pos = np.argsort(-target, kind="stable")[:4]
    idx = np.union1d(top, pos)
    feats = x[idx]
    y = target[idx]
    if not np.isfinite(z).all() or not len(idx):
        raise ValueError("Missing or invalid input")
    coeff = 1.0 / len(y)
    y = (y - y.mean()) / max(y.std(), 0.075)
    scale = (coeff * importance) ** 0.5
    return (feats - feats.mean(axis=0)) * np.float32(scale), y * scale


def hard_equation(cache, fit_ids, beta):
    mean_weight = sum(cache[i][3] for i in fit_ids)
    g = np.zeros((len(beta), len(beta)), dtype=float)
    b = np.zeros(len(beta))
    for a in range(0, len(fit_ids), 128):
        rows = [hard_case(*cache[i][:3], beta) for i in fit_ids[a : a + 128]]
        X, Y = map(np.concatenate, zip(*rows, strict=True))
        g += X.T @ X
        b += X.T @ Y.astype("f")
    return g / mean_weight, b / mean_weight


def designs(rows):
    cache = {}
    for i, r in rows.items():
        w = r.weight**0.5
        quality = min(1.0, np.exp(0.43 * (2.5 - r.y.min()))) ** 2
        cache[i] = (
            loom.design(r, "reduced", "raw"),
            training.target(r.measured),
            w * quality,
            w,
        )
    return cache


def fit(t, rows, final=False):
    cache = designs(rows)

    def obs(i):
        x, y, _, _ = cache[i]
        return current.preference(rows[i], x, rows[i].measured, ys=y[:, None])

    cold = current.fold_equations(t, obs, 373, final)
    betas = {}
    stats = {}
    splits = [(0, (t.ids, []))] if final else list(enumerate(t.folds, 1))
    for k, (ids, check) in splits:
        g, b = cold[k]
        b = b[:, 0]
        start = flint.solve_score((g, b), 0.03)
        hard, yt = hard_equation(cache, ids, start)
        variants = {"control": start}
        for strength in (0.25, 0.75, 1.0):
            variants[f"focused_{strength:g}"] = flint.solve_score(
                (
                    (1 - strength) * g + strength * hard,
                    (1 - strength) * b + strength * yt,
                ),
                0.03,
            )
        betas[k] = variants
        stats[k] = dict(
            fit=digest(ids),
            check=digest(check),
            coefficients={name: beta.tolist() for name, beta in variants.items()},
        )
    return betas, stats, cache


def run(kit, base, root, dest):
    start = monotonic()
    dest.mkdir(exist_ok=False)
    with Training(kit) as t:
        rows, lineage = loom.join(t, [base / root], False)
        betas, stats, cache = fit(t, rows)
        methods = list(betas[1])
        chosen = {}
        for k, (_, check) in enumerate(t.folds, 1):
            m = np.column_stack([betas[k][name] for name in methods])
            for i in check:
                if i in chosen:
                    raise ValueError("Duplicate check")
                chosen[i] = (cache[i][0] @ m).argmax(axis=0).tolist()
        if set(chosen) != set(t.ids):
            raise ValueError("Missing check")
        metrics = {}
        for j, name in enumerate(methods):
            v = summary(t, t.ids, [rows[i].measured[chosen[i][j]] for i in t.ids])
            metrics[name] = v
            print(
                name,
                [
                    (round(z["2"]["group"], 4), z["2"]["hits"], z["1"]["hits"])
                    for z in v.values()
                ],
                round(monotonic() - start),
                flush=True,
            )
        write(dest / "models.json", stats)
        write(dest / "winners.json", chosen)
        write(
            dest / "manifest.json",
            dict(
                data=t.provenance(),
                lineage=lineage,
                methods=methods,
                metrics=metrics,
                weights=digest(stats),
                predictions=digest(chosen),
                source=sha(__file__),
                fold_code=sha(current.__file__),
                design=sha(loom.__file__),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("root")
    p.add_argument("dest", type=Path)
    run(**vars(p.parse_args()))
