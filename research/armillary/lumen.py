"""Lumen. Change only the receptor-facing terms of the original empirical fit.

Use exactly the Reach training stream, target, group weights, folds and
ridge for the old terms. Verify the 609-term baseline before prediction.
The first comparison evaluates geometry only, with no validation inputs.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from types import SimpleNamespace
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve
from docking.keystone import truss
from research.keystone.truss import fit_score
from research.rapids import current, loom
from research.tributary.kit import Training, digest, load, sha, write
from . import apsis, capsule, penumbra, heliograph, equinox, eclipse
from .samples import require

WIDTH = 609 + penumbra.WIDTH


def inputs(t, base):
    rows, labels, models, buf, offsets, cert = apsis.evidence(t, base)
    patches, proof = penumbra.read(t, base)
    return (
        rows,
        labels,
        models,
        buf,
        offsets,
        patches,
        dict(
            upstream=cert,
            surface=proof,
            solver=sha(current.__file__),
            code=sha(__file__),
        ),
    )


def project(name):
    return np.r_[np.arange(609), 609 + penumbra.columns()[name]]


def refit(gram, rhs, columns, reg):
    scale = np.maximum(gram.diagonal(), 0.04)
    scale[[truss.COLUMNS.index(v) for v in truss.BURIED]] *= 0.5
    scale[:609] *= 0.01
    scale[609:] *= reg
    sol = solve(
        gram[np.ix_(columns, columns)] + np.diag(scale[columns]),
        rhs[columns],
        assume_a="pos",
    )
    require(np.isfinite(sol).all(), "Nonfinite energy")
    return sol


def fit(kit, base, out):
    start = monotonic()
    with Training(kit) as t:
        rows, labels, models, buf, offsets, patches, stamp = inputs(t, base)
        lookup = {i: j for j, i in enumerate(t.ids)}

        def read_case(i):
            j = lookup[i]
            labels_j = capsule.get(base / "quadrant", labels[j])
            a, b = buf["runs"][j, :2]
            sel = slice(offsets[j] + a, offsets[j] + a + b)
            x = np.column_stack((buf["core"][sel], patches[sel]))
            d = labels_j["d"][a : a + b]
            case = loom.Alternative(x, labels_j["y"], t.data.rows[i]["weight"], d, None)
            require(
                len(d) == len(x) == len(case.y) and np.isfinite(x).all(), "Bad terms"
            )
            return current.preference(case, x, d)

        eq = current.fold_equations(t, read_case, WIDTH)
        fits = {}
        for k, (train, held) in enumerate(t.folds, 1):
            g, y = eq[k]
            b = y[:, 1]
            error = np.max(
                abs(fit_score(g[:609, :609], b[:609]) - models[k,][0]["reach"])
            )
            require(error < 1.0e-5, "Changed control fit")
            weights = {}
            for name in penumbra.columns():
                columns = project(name)
                for reg in (0.01, 0.05):
                    beta = refit(g, b, columns, reg)
                    weights[f"{name}.{reg:g}"] = beta.tolist()
            fits[str(k)] = dict(
                train=digest(train),
                check=digest(held),
                maximum=float(error),
                weights=weights,
            )
            print(k, float(error), round(monotonic() - start, 1), flush=True)
        write(out, dict(source=stamp, models=fits, checksum=digest(fits)))


def matrices(t, reference, path, stamp):
    book = load(path)
    require(
        book["source"] == stamp and book["checksum"] == digest(book["models"]),
        "Invalid energy",
    )
    entries = {}
    sizes = {}
    names = None
    for k, (train, check) in enumerate(t.folds, 1):
        stage = book["models"][str(k)]
        require(
            stage["train"] == digest(train)
            and stage["check"] == digest(check)
            and stage["maximum"] < 1.0e-5,
            "Wrong fold",
        )
        if names is None:
            names = ["reach", *sorted(stage["weights"])]
        require(names[1:] == sorted(stage["weights"]), "Mismatched roster")
        prior = truss.expand(reference[k,][0]["reach"])
        values = np.zeros((WIDTH, len(names) - 1))
        for j, name in enumerate(names[1:]):
            cols = project(name.split(".")[0])
            sizes[name] = len(cols)
            values[cols, j] = stage["weights"][name]
        entries[k] = (prior, values)
    return entries, names, sizes, digest(book)


def one(i):
    path, rows, buf, offsets, patches, parameters = _prediction
    table = capsule.get(path, rows[i])
    sys = SimpleNamespace(symmetry=table["symmetry"])
    region = slice(offsets[i], offsets[i + 1])
    original, w = parameters[rows[i]["fold"]]
    base = table["x"].T.copy() @ original
    logits = np.column_stack((buf["core"][region], patches[region])) @ w
    return np.stack([heliograph.pick(sys, table["xyz"], z) for z in (base, *logits.T)])


def propose(kit, base, model, out, workers):
    global _prediction
    start = monotonic()
    with Training(kit) as t:
        rows, _, reference, buf, offsets, patches, stamp = inputs(t, base)
        params, names, sizes, proof = matrices(t, reference, model, stamp)
    _prediction = base / "orrery", rows, buf, offsets, patches, params
    out.mkdir(exist_ok=False)
    a = np.empty((len(rows), len(names), heliograph.ENTRIES), np.int32)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for j, item in enumerate(pool.map(one, range(len(rows)), chunksize=5)):
            a[j] = item
            if (j + 1) % 500 == 0:
                print(j + 1, round(monotonic() - start, 1), flush=True)
    file = out / "placements.npy"
    np.save(file, a, allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            models=names,
            dimensions=sizes,
            fit=proof,
            choices=sha(file),
            procedure=sha(heliograph.__file__),
            seconds=monotonic() - start,
        ),
    )


def score(kit, base, model, path, out):
    with Training(kit) as t:
        stamp = load(path / "manifest.json")
        _, rows, labels, reference, upstream = equinox.verified(
            t, base, base / "equinox.json"
        )
        registry = stamp["source"]
        _, names, sizes, proof = matrices(t, reference, model, registry)
        p = path / "placements.npy"
        require(
            stamp["models"] == names
            and stamp["dimensions"] == sizes
            and proof == stamp["fit"]
            and sha(p) == stamp["choices"]
            and registry["code"] == sha(__file__)
            and registry["upstream"]["data"] == t.provenance()
            and registry["upstream"]["upstream"] == upstream
            and registry["surface"] == digest(load(base / "penumbra/manifest.json"))
            and stamp["procedure"] == sha(heliograph.__file__),
            "Unrecognized predictions",
        )
        choices = np.load(p, allow_pickle=False)
        heliograph.valid(choices, [r["poses"] for r in rows])
        control = load(base / "eclipse-pred.json")
        require(
            control["weights"] == upstream
            and control["sealed"] == digest(control["choices"]),
            "Changed geometric baseline",
        )
        groups = defaultdict(list)
        for decisions, r, prior in zip(
            choices, labels, control["choices"], strict=True
        ):
            require(
                np.array_equal(decisions[0, :48], prior["picks"]["top48.reach"])
                and decisions[0, 48] == prior["picks"]["vote.reach"][0],
                "Control changed",
            )
            d = np.r_[capsule.get(base / "quadrant", r)["d"], np.inf][decisions]
            groups["score"].append(d[:, 0])
            groups["vote"].append(d[:, 48])
            for k in (3, 5, 9):
                groups[f"modes{k}"].append(d[:, 48 : 48 + k].min(1))
            groups["top48"].append(d[:, :48].min(1))
        result = eclipse.summarize(
            t,
            {
                f"{k}.{n}": a
                for k, vs in groups.items()
                for n, a in zip(names, np.asarray(vs).T, strict=True)
            },
        )
        write(
            out,
            dict(
                source=sha(__file__),
                predictions=digest(stamp),
                geometry=result,
                poses=sum(r["poses"] for r in rows),
            ),
        )
        for name, v in result.items():
            a = v["cross"]
            print(
                name, a["hits"], a["within_1"], f"{a['group']:.2%}", v["redock"]["hits"]
            )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "model"):
        p.add_argument(k, type=Path)
    p.add_argument("--propose", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.score:
        score(a.kit, a.base, a.model, a.propose, a.score)
    elif a.propose:
        propose(a.kit, a.base, a.model, a.propose, a.workers)
    else:
        fit(a.kit, a.base, a.model)
