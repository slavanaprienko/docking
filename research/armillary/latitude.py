"""Latitude. Adjust empirical coefficients before making the shortlist.

Fit a shared vector and a linear response to the supplied query and pocket.
A separate model uses variation among raw placements of that same molecule.
The resulting per-query coefficients multiply the original 609 terms.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix

from docking.keystone import truss
from research.keystone.truss import project, fit_score
from research.tributary.kit import Training, sha, digest, load, write
from . import capsule, equinox, heliograph, lumen, mariner, sunline, tellurion
from .samples import require

CORE = 609
# Exclude two legacy search scores, plus redundant indicators of the
# backbone, side chain and aggregate intra-ligand clash.
RESPOND = np.delete(np.arange(69), [0, 1, 42, 43, 60])
N = 12
FULL = CORE + N * len(RESPOND)
WIDTH = FULL + CORE
COSTS = (0.01, 0.05, 0.25)


def scenarios():
    return {
        f"{name}.{reg:g}": (name, reg)
        for name in ("query", "pocket", "both", "dispersion")
        for reg in COSTS
    }


def active(name):
    core = np.arange(CORE)
    ids = np.arange(CORE, FULL).reshape(N, len(RESPOND))
    if name == "dispersion":
        return np.r_[core, FULL:WIDTH]
    options = {"query": ids[:6], "pocket": ids[6:], "both": ids}
    return np.r_[core, options[name].ravel()]


def context(t, base):
    x, proof = mariner.read(t, base / "mariner.json")
    z = tellurion.characterize(x)
    require(z.shape == (len(t.ids), N), "Incomplete context")
    return z, proof


def conditioning(mu, sd):
    """Map centered, scaled coefficients to unscaled per-query inputs."""
    require(
        len(mu) == N
        and mu.shape == sd.shape
        and sd.min() > 0
        and np.isfinite(mu).all()
        and np.isfinite(sd).all(),
        "Invalid scale",
    )
    cols = np.arange(CORE, FULL)
    indices = np.arange(WIDTH)
    scale = np.ones(WIDTH)
    scale[cols] = np.repeat(1.0 / sd, len(RESPOND))
    offsets = -np.repeat(mu / sd, len(RESPOND))
    return csc_matrix(
        (
            np.r_[scale, offsets],
            (np.r_[indices, np.tile(RESPOND, N)], np.r_[indices, cols]),
        ),
        shape=(WIDTH, WIDTH),
    )


def dispersion(x):
    """Only the unfitted second search sets the scale, even at inference."""
    require(
        x.ndim == 2 and x.shape[1] == CORE and len(x) > 0 and np.isfinite(x).all(),
        "Missing within-query variation",
    )
    return 1.0 / np.maximum(0.2, np.std(x.astype(float), axis=0))


def stretch(x, z, spread=None):
    z = np.asarray(z)
    require(z.shape == (N,) and np.isfinite(z).all(), "Bad features")
    part = (x[:, None, RESPOND] * z[None, :, None]).reshape(len(x), -1)
    scale = dispersion(x) if spread is None else spread
    return np.column_stack((x, part, x * scale))


def effective(z, spread, name, w):
    require(len(w) == len(active(name)) and np.isfinite(w).all(), "Wrong score model")
    result = w[:CORE].copy()
    if name == "dispersion":
        result += w[CORE:] * spread
    else:
        selected = {"query": z[:6], "pocket": z[6:], "both": z}[name]
        result[RESPOND] += selected @ w[CORE:].reshape(len(selected), len(RESPOND))
    return result


def inputs(t, base):
    _, rows, labels, registry, key = equinox.verified(t, base, base / "equinox.json")
    z, source = context(t, base)
    return (
        rows,
        labels,
        registry,
        z,
        dict(
            training=t.provenance(),
            control=key,
            source=sha(__file__),
            terms=RESPOND.tolist(),
            context=source,
            description=sha(tellurion.__file__),
            observations=sha(equinox.__file__),
            solver=sha(lumen.__file__),
        ),
    )


def block(job):
    base, rows, labels, z, weights = _train
    mask, ids = job
    pieces = []
    for i in ids:
        data = capsule.get(base / "orrery", rows[i])
        lab = capsule.get(base / "quadrant", labels[i])
        x, y, w, c = next(equinox.observations(data, lab, weights[i]))
        # The same uncentered slice sets the per-query scale on both sides.
        a, b = data["counts"][:2]
        spread = dispersion(project(data["x"][:, a : a + b].T.copy()))
        extra = stretch(x, z[i], spread).astype("f")
        # Keep all four response columns and the Reach block sizes. A single
        # column changes the single-precision reduction from GEMM to GEMV.
        pieces.append((extra, y, w, c))
    return mask, len(ids), equinox.stats(pieces)


def estimate(k):
    equations, registered, z, folds, membership = _solver
    train, check = folds[k - 1]
    g, b, u = equations[k,]["reach"]
    core = fit_score(g[:CORE, :CORE] / u, b[:CORE, 1] / u)
    error = float(np.max(abs(core - registered[k,][0]["reach"])))
    require(error < 1.0e-5, f"Control weight mismatch in fold {k}: {error}")
    which = membership[k]
    require(len(train) == len(which), "Lost training queries")
    mu, sd = tellurion.calibrate(z[which])
    m = conditioning(mu, sd)
    gram = (m.T @ (m.T @ (g / u)).T).T
    gram = 0.5 * (gram + gram.T)
    target = m.T @ (b[:, 1] / u)
    weights = {}
    for tag, (name, reg) in scenarios().items():
        cols = active(name)
        v = lumen.refit(gram, target, cols, reg)
        beta = m[:, cols] @ v
        require(
            np.count_nonzero(beta) == np.count_nonzero(beta[cols])
            and np.isfinite(beta).all(),
            "Coefficient mapping error",
        )
        weights[tag] = beta[cols].tolist()
    return str(k), dict(
        train=digest(train), check=digest(check), error=error, weights=weights
    )


def fit(kit, base, model, workers):
    global _train, _solver
    start = monotonic()
    with Training(kit) as t:
        rows, labels, registered, z, mark = inputs(t, base)
        _train = base, rows, labels, z, [t.data.rows[v]["weight"] for v in t.ids]
        jobs = [
            (mask, ids[j : j + 128])
            for mask, ids in equinox.memberships(t).items()
            for j in range(0, len(ids), 128)
        ]
        equations = {(k,): {} for k in range(1, 6)}
        covered = {k: [] for k in range(1, 6)}
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for j, ((mask, ids), (keys, n, stats)) in enumerate(
                zip(jobs, pool.map(block, jobs), strict=True), 1
            ):
                require(mask == keys and len(ids) == n, "Wrong accumulation block")
                equinox.add(equations, [(k,) for k in mask], "reach", stats)
                for k in mask:
                    covered[k].extend(ids)
                if j % 10 == 0 or j == len(jobs):
                    print(
                        "Blocks",
                        j,
                        len(jobs),
                        round(monotonic() - start, 2),
                        flush=True,
                    )
        for k, (allowed, _) in enumerate(t.folds, 1):
            require(
                len(allowed) == len(covered[k])
                and set(allowed) == {t.ids[j] for j in covered[k]},
                "Wrong training contributors",
            )
        _solver = equations, registered, z, t.folds, covered
        with ProcessPoolExecutor(
            min(workers, 5), mp_context=mp.get_context("fork")
        ) as pool:
            models = dict(pool.map(estimate, range(1, 6)))
        for k, r in models.items():
            print("Fit", k, r["error"], round(monotonic() - start, 2), flush=True)
        write(model, dict(source=mark, models=models, sealed=digest(models)))


def read(t, base, model):
    rows, labels, registry, z, mark = inputs(t, base)
    book = load(model)
    fits = book["models"]
    require(
        book["source"] == mark and digest(fits) == book["sealed"] and len(fits) == 5,
        "Unverified coefficients",
    )
    sizes = {tag: len(active(name)) for tag, (name, reg) in scenarios().items()}
    names = ["reach", *sizes]
    models = {}
    for k, (train, check) in enumerate(t.folds, 1):
        fit = fits[str(k)]
        require(
            fit["train"] == digest(train)
            and fit["check"] == digest(check)
            and set(fit["weights"]) == set(sizes)
            and fit["error"] < 1.0e-5,
            "Incorrect training group",
        )
        models[k] = (
            registry[k,][0]["reach"],
            {key: np.asarray(v) for key, v in fit["weights"].items()},
            registry[k,][1],
        )
    return rows, labels, models, z, names, sizes, digest(book), mark["control"]


def expand(raw, z, model, tags):
    original, table, force = model
    a, b = raw["counts"][:2]
    spread = dispersion(project(raw["x"][:, a : a + b].T.copy()))
    values = {"reach": original}
    for tag in tags:
        if tag != "reach":
            name, _ = scenarios()[tag]
            values[tag] = effective(z, spread, name, table[tag])
    return values, force


def one(i):
    base, rows, models, z, names = _test
    row = rows[i]
    raw = capsule.get(base / "orrery", row)
    v, _ = expand(raw, z[i], models[row["fold"]], names)
    x = raw["x"].T.copy()
    sys = SimpleNamespace(symmetry=raw["symmetry"])
    return np.stack(
        [heliograph.pick(sys, raw["xyz"], x @ truss.expand(v[n])) for n in names]
    )


def predict(kit, base, model, out, workers):
    global _test
    with Training(kit) as t:
        rows, _, models, z, names, sizes, proof, _ = read(t, base, model)
    _test = base, rows, models, z, names
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        table = np.stack(list(pool.map(one, range(len(rows)), chunksize=8)))
    heliograph.valid(table, [r["poses"] for r in rows])
    path = out / "placements.npy"
    np.save(path, table, allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            models=names,
            fit=proof,
            dimensions=sizes,
            choices=sha(path),
            source=sha(__file__),
            procedure=sha(heliograph.__file__),
            workers=workers,
        ),
    )


def replay(out, rows, stamp, names, sizes, proof):
    path = out / "placements.npy"
    require(
        stamp["dimensions"] == sizes
        and stamp["models"] == names
        and stamp["fit"] == proof
        and stamp["choices"] == sha(path)
        and stamp["source"] == sha(__file__)
        and stamp["procedure"] == sha(heliograph.__file__),
        "Changed prediction code, dimensions or inputs",
    )
    table = np.load(path, allow_pickle=False)
    require(
        table.shape == (len(rows), len(names), heliograph.ENTRIES),
        "Incomplete predictions",
    )
    heliograph.valid(table, [r["poses"] for r in rows])
    return table


def score(kit, base, model, out, report):
    with Training(kit) as t:
        rows, labels, _, _, names, sizes, proof, control = read(t, base, model)
        stamp = load(out / "manifest.json")
        table = replay(out, rows, stamp, names, sizes, proof)
        stats, selected = sunline.diagnostics(
            t, base, labels, names, table, stamp, control
        )
        write(
            report,
            dict(
                source=sha(__file__),
                predictions=digest(stamp),
                geometry=stats,
                selected=selected,
                poses=sum(r["poses"] for r in rows),
            ),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "model"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--predict", type=Path)
    p.add_argument("--score", type=Path)
    a = p.parse_args()
    if a.score:
        score(a.kit, a.base, a.model, a.predict, a.score)
    elif a.predict:
        predict(a.kit, a.base, a.model, a.predict, a.workers)
    else:
        fit(a.kit, a.base, a.model, a.workers)
