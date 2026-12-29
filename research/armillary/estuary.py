"""Estuary. Learn one common energy while absorbing task-specific biases.

Task labels determine training contrasts only. Nothing in the application
matrix, or in the code choosing a column, depends on the task at inference.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from itertools import combinations
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve

from docking.keystone import truss
from research.keystone.truss import fit_score
from research.rapids import current, loom
from research.tributary.kit import Training, sha, digest, write, load
from . import alidade, caliper, capsule, equinox, heliograph, lumen, sunline
from .samples import require

CORE = 609
D = CORE + caliper.WIDTH
COMMON = np.arange(CORE)
BOX = np.r_[3:6, 8:12]
CORRECTIONS = dict(offset=BOX, expanded=np.r_[BOX, CORE:D], full=COMMON)
WEIGHT = {"cross": 0.0, "tenth": 0.10, "third": 1.0 / 3.0}


def specs():
    cols = {k: COMMON for k in WEIGHT}
    for kind in CORRECTIONS:
        for m in ("equal", "weak"):
            cols[kind + "." + m] = COMMON
    for k in ("midpoint", "all"):
        cols[k + ".cross"] = np.r_[COMMON, CORE + caliper.Box.columns()[k]]
    return cols


def shared(g, b, sub, reg, cols, rate):
    """The nuisance columns have nonzero entries only in the redocking rows."""
    h = np.block(
        [
            [g[:CORE, :CORE], sub[:CORE, cols]],
            [sub[cols, :CORE], sub[np.ix_(cols, cols)]],
        ]
    )
    y = np.r_[b[:CORE], reg[cols]]
    scale = np.maximum(0.04, np.diag(g))
    scale[[truss.COLUMNS.index(v) for v in truss.BURIED]] *= 0.5
    ridge = 0.01 * np.r_[scale[:CORE], rate * scale[cols]]
    coef = solve(h + np.diag(ridge), y, assume_a="pos")
    require(np.isfinite(coef).all(), "Nonfinite fit")
    return coef[:CORE], coef[CORE:]


def estimates(eq):
    a, y, ma = eq["cross"]
    b, z, mb = eq["redock"]
    require(ma > 0 and mb > 0, "Need both tasks")

    def pooled(share):
        u = ma + share * mb
        return (a + share * b) / u, (y[:, 1] + share * z[:, 1]) / u

    g, rhs = pooled(1.0)
    yield "control", fit_score(g[:CORE, :CORE], rhs[:CORE]), np.array([])
    for key, weight in WEIGHT.items():
        q, v = pooled(weight)
        yield key, fit_score(q[:CORE, :CORE], v[:CORE]), np.array([])
    for kind, cols in CORRECTIONS.items():
        for tag, rate in (("equal", 1.0), ("weak", 0.2)):
            beta, extra = shared(g, rhs, b / (ma + mb), z[:, 1] / (ma + mb), cols, rate)
            yield kind + "." + tag, beta, extra
    g, rhs = pooled(0.0)
    groups = specs()
    for k in ("midpoint.cross", "all.cross"):
        yield k, lumen.refit(g, rhs, groups[k], 0.05), np.array([])


def source(t, base):
    rows, labels, reference, extra, info = alidade.evidence(t, base, caliper.Box)
    ctrl = load(base / "ephemeris/control.json")
    require(
        [ctrl["terms"][i] for i in BOX]
        == [
            "pose." + n
            for n in (
                "box_offset",
                "offset_sq",
                "offset_max",
                "center_atom_mean",
                "outer",
                "inner",
                "wall",
            )
        ],
        "Unexpected offset columns",
    )
    return rows, labels, reference, extra, dict(inputs=info, code=sha(__file__))


def group_task(job):
    base, weights, rows, labels, extra = _context
    mask, kind, ids = job
    design = []
    for i in ids:
        raw = capsule.get(base / "orrery", rows[i])
        fields = capsule.get(base / "envelope", extra[i])["features"]
        v = capsule.get(base / "quadrant", labels[i])
        a, b = raw["counts"][:2]
        take = slice(a, a + b)
        x = alidade.design(raw, fields)[take]
        d = v["d"][take]
        require(len(d) == len(x) == len(v["y"]), "Mismatched training sample")
        row = loom.Alternative(x, v["y"], weights[i], d, None)
        design.append(current.preference(row, x, d))
    return mask, kind, len(ids), equinox.stats(design)


def run(kit, base, out, workers):
    global _context
    start = monotonic()
    with Training(kit) as t:
        rows, labels, ref, extra, info = source(t, base)
        w = np.array([t.data.rows[k]["weight"] for k in t.ids])
        task = [t.data.rows[k]["task"] for k in t.ids]
        require(set(task) == {"cross", "redock"} and min(w) > 0, "Wrong tasks")
        _context = base, w, rows, labels, extra
        jobs = []
        for mask, ids in equinox.memberships(t).items():
            for kind in ("cross", "redock"):
                group = [i for i in ids if task[i] == kind]
                jobs.extend(
                    (mask, kind, group[j : j + 64]) for j in range(0, len(group), 64)
                )
        eq = {p: {} for p in equinox.KEYS}
        n = 0
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for mask, kind, count, stats in pool.map(group_task, jobs):
                pairs = [(k,) for k in mask] + list(combinations(mask, 2))
                equinox.add(eq, pairs, kind, stats)
                n += count
                if n % 500 < count:
                    print(n, round(monotonic() - start, 1), flush=True)
        models = {}
        for pair in equinox.KEYS:
            train, check = equinox.split(t, pair)
            weights = {}
            nuisance = {}
            error = None
            for name, beta, discard in estimates(eq[pair]):
                if name == "control":
                    error = float(np.max(abs(beta - ref[pair][0]["reach"])))
                    require(error < 1.0e-5, "Reconstructed energy drifted")
                    continue
                weights[name] = beta.tolist()
                nuisance[name] = discard.tolist()
            require(set(weights) == set(specs()) and error is not None, "Missing fit")
            models[equinox.key(pair)] = dict(
                train=digest(train),
                check=digest(check),
                weights=weights,
                discarded=nuisance,
                error=error,
                task_mass={name: eq[pair][name][-1] for name in ("cross", "redock")},
            )
            print(pair, error, round(monotonic() - start, 2), flush=True)
        write(out, dict(source=info, models=models, sealed=digest(models)))


def read(t, base, path):
    rows, labels, ref, extra, info = source(t, base)
    book = load(path)
    data = book["models"]
    require(
        book["source"] == info
        and digest(data) == book["sealed"]
        and len(data) == len(equinox.KEYS),
        "Unverified partial-pooling fit",
    )
    groups = specs()
    names = ["reach", *sorted(groups)]
    size = {k: len(v) for k, v in groups.items()}
    matrices = {}
    for pair in equinox.KEYS:
        train, held = equinox.split(t, pair)
        record = data[equinox.key(pair)]
        require(
            record["train"] == digest(train)
            and record["check"] == digest(held)
            and 0 <= record["error"] < 1.0e-5
            and set(record["weights"]) == set(groups),
            "Wrong fitted partition",
        )
        beta = np.zeros((D, len(groups)))
        for j, k in enumerate(names[1:]):
            cols = groups[k]
            require(size[k] == len(record["weights"][k]), "Wrong common dimensions")
            beta[cols, j] = record["weights"][k]
        require(np.isfinite(beta).all(), "Nonfinite potentials")
        matrices[pair] = (ref[pair][0]["reach"], beta, ref[pair][1])
    return rows, labels, extra, matrices, names, size, digest(book)


def predict(i):
    base, rows, extra, models = _prediction
    record = rows[i]
    raw = capsule.get(base / "orrery", record)
    box = capsule.get(base / "envelope", extra[i])["features"]
    system = SimpleNamespace(symmetry=raw["symmetry"])
    result = sunline.energies(raw, box, models[record["fold"],])
    return np.stack([heliograph.pick(system, raw["xyz"], z) for z in result.T])


def freeze(kit, base, model, out, workers):
    global _prediction
    start = monotonic()
    with Training(kit) as t:
        rows, _, extra, models, names, size, proof = read(t, base, model)
    _prediction = base, rows, extra, models
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        choices = np.stack(list(pool.map(predict, range(len(rows)), chunksize=6)))
    heliograph.valid(choices, [r["poses"] for r in rows])
    path = out / "placements.npy"
    np.save(path, choices, allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            procedure=sha(heliograph.__file__),
            models=names,
            fit=proof,
            dimensions=size,
            choices=sha(path),
            seconds=monotonic() - start,
        ),
    )
    print(choices.shape, round(monotonic() - start, 1))


def score(kit, base, model, path, out):
    with Training(kit) as t:
        rows, labels, _, _, names, size, proof = read(t, base, model)
        stamp = load(path / "manifest.json")
        f = path / "placements.npy"
        require(
            stamp["source"] == sha(__file__)
            and stamp["procedure"] == sha(heliograph.__file__)
            and stamp["models"] == names
            and stamp["fit"] == proof
            and stamp["dimensions"] == size
            and stamp["choices"] == sha(f),
            "Unrecognized deployment",
        )
        table = np.load(f, allow_pickle=False)
        heliograph.valid(table, [r["poses"] for r in rows])
        ref = load(model)["source"]["inputs"]["control"]
        result, selected = sunline.diagnostics(
            t, base, labels, names, table, stamp, ref
        )
        write(
            out,
            dict(
                source=sha(__file__),
                predictions=digest(stamp),
                geometry=result,
                poses=sum(r["poses"] for r in rows),
                selected=selected,
            ),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "model"):
        p.add_argument(k, type=Path)
    p.add_argument("--predict", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.score:
        score(a.kit, a.base, a.model, a.predict, a.score)
    elif a.predict:
        freeze(a.kit, a.base, a.model, a.predict, a.workers)
    else:
        run(a.kit, a.base, a.model, a.workers)
