"""Fit conditional pair energies from native, rotated and sampled placements.

Only rows belonging to a fitting partition contribute to its normal equations.
No coordinate file from this calculation is needed to score a new molecule.
"""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve

from research.tributary.kit import Training, digest, sha, load, write
from . import capsule, equinox, janus, opposition, sundog
from .samples import require

SOURCES = ("turn", "match", "sample")
STYLES = ("base", "rings", "all")
RIDGE = 0.09


def fields(mode):
    require(mode in STYLES, "Unexpected plane set")
    core = np.arange(janus.CORE)
    if mode == "base":
        return core
    return np.r_[core, janus.CORE + sundog.columns()[mode]]


def contrasts(name):
    """Pair each rigid rival with its equally displaced reference."""
    require(name in SOURCES, "Missing contrast")
    w = janus.DRAWS
    total = janus.EXAMPLES
    a = np.arange(w)
    if name == "sample":
        b = np.arange(total - janus.RAW, total)
        return np.repeat(a, len(b)), np.tile(b, len(a))
    start = (1 + (0 if name == "turn" else janus.N)) * w
    return np.tile(a, janus.N), start + np.arange(janus.N * w)


def examples(d, weights, name):
    a, b = contrasts(name)
    # An equivalent orientation may be close under a different symmetry map.
    # Never penalize it for being on the synthetic side of the experiment.
    valid = (d[:, a] <= 2.0) & (d[:, b] > 2.0)
    wt = (
        valid * np.sqrt(weights[:, None]) / np.maximum(1.0, valid.sum(1, keepdims=True))
    )
    i, j = np.nonzero(valid)
    return i, a[j], b[j], wt[i, j]


def equation(x, ids, d, w, name):
    left, a, b, v = examples(d[ids], w[ids], name)
    i = np.asarray(ids)[left]
    dim = x.shape[-1]
    gram = np.zeros((dim, dim))
    rhs = np.zeros(dim)
    for j in range(0, len(i), 3072):
        h = slice(j, j + 3072)
        z = x[i[h], a[h]] - x[i[h], b[h]]
        rhs += v[h].astype("f") @ z
        z *= np.sqrt(v[h, None]).astype("f")
        gram += z.T @ z
    return gram, rhs, float(v.sum()), int(len(i))


def fuse(values):
    return tuple(sum(v) for v in zip(*values, strict=True))


def estimate(eq, mode):
    gram, b, scale, n = eq
    require(
        scale > 0 and len(gram) == len(b) == janus.TOTAL and n > 0,
        "No admissible training pairs",
    )
    cols = fields(mode)
    penalty = RIDGE * np.maximum(np.diag(gram)[cols], 0.02 * scale)
    beta = solve(gram[np.ix_(cols, cols)] + np.diag(penalty), b[cols], assume_a="pos")
    require(np.isfinite(beta).all(), "Invalid orientation coefficients")
    return dict(n=n, beta=beta.tolist())


def header(t, base):
    rows, stamp = janus.evidence(t, base)
    d, proof = opposition.read(base, len(rows), janus.EXAMPLES)
    source = dict(examples=stamp, target=proof, data=t.provenance(), code=sha(__file__))
    return rows, d, source


def run(kit, base, out):
    start = monotonic()
    with Training(kit) as t:
        rows, d, proof = header(t, base)
        x = np.empty((len(rows), janus.EXAMPLES, janus.TOTAL), np.float32)
        weights = np.array([t.data.rows[i]["weight"] for i in t.ids])
        shape = []
        for i, r in enumerate(rows):
            packet = capsule.get(base / "janus", r)
            x[i] = packet["x"]
            shape.append(packet["match"])
        require(
            np.isfinite(x).all() and np.isfinite(d).all() and min(weights) > 0,
            "Bad measurements",
        )
        subsets = equinox.memberships(t)
        models = {}
        for pair in equinox.KEYS:
            train, check = equinox.split(t, pair)
            models[equinox.key(pair)] = dict(
                fit=digest(train), check=digest(check), weights={}
            )
        matched = np.asarray(shape)
        diagnostics = dict(
            before=float(np.median(matched[:, :, 0])),
            after=float(np.median(matched[:, :, 1])),
            close=int((matched[:, :, 1] <= 2.0).sum()),
            total=int(matched[:, :, 1].size),
        )
        totals = {p: [] for p in equinox.KEYS}
        for name in SOURCES:
            stats = {
                k: equation(x, ids, d, weights, name) for k, ids in subsets.items()
            }
            for pair in equinox.KEYS:
                eq = fuse([v for mask, v in stats.items() if set(pair) <= set(mask)])
                totals[pair].append(eq)
                target = models[equinox.key(pair)]["weights"]
                for mode in STYLES:
                    target[f"{name}.{mode}"] = estimate(eq, mode)
            print(name, round(monotonic() - start, 2), flush=True)
        for pair in equinox.KEYS:
            fit = fuse(totals[pair])
            for mode in STYLES:
                models[equinox.key(pair)]["weights"][f"mixed.{mode}"] = estimate(
                    fit, mode
                )
        write(
            out,
            dict(
                source=proof, diagnostic=diagnostics, models=models, seal=digest(models)
            ),
        )
        print(len(models), len(models["1"]["weights"]), round(monotonic() - start, 1))


def verify(t, base, path):
    rows, stamp = janus.evidence(t, base)
    labels = load(base / "opposition/manifest.json")
    book = load(path)
    proof = dict(
        examples=stamp, target=digest(labels), data=t.provenance(), code=sha(__file__)
    )
    models = book["models"]
    require(
        book["source"] == proof
        and book["seal"] == digest(models)
        and len(rows) == len(t.ids)
        and len(models) == len(equinox.KEYS),
        "Unverified contrast fit",
    )
    names = [f"{n}.{style}" for n in (*SOURCES, "mixed") for style in STYLES]
    matrices = {}
    for pair in equinox.KEYS:
        m = models[equinox.key(pair)]
        train, check = equinox.split(t, pair)
        require(
            m["fit"] == digest(train)
            and m["check"] == digest(check)
            and set(m["weights"]) == set(names),
            "Unexpected exclusions",
        )
        matrix = np.zeros((janus.TOTAL, len(names)))
        for j, name in enumerate(names):
            cols = fields(name.split(".")[1])
            model = m["weights"][name]
            require(
                model["n"] > 0 and len(model["beta"]) == len(cols),
                "Wrong number of terms",
            )
            matrix[cols, j] = model["beta"]
        require(np.isfinite(matrix).all(), "Invalid fit")
        matrices[pair] = matrix
    return names, matrices, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
