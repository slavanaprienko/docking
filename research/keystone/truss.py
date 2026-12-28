"""Refit the 999-coefficient six-search model directly in a smaller basis.

The coverage penalty is halved after deleting the redundant exposed term.
For a difference of two coefficients, this is the induced minimum quadratic
penalty. Training solves only for the retained variables.
"""

from pathlib import Path
import argparse
import numpy as np
from scipy.linalg import solve
from docking.keystone import truss, graft
from docking.tributary import chemistry
from docking.rapids import sluice
from research.tributary.kit import Training, digest, sha, load, write
from research.tributary.sample import packet, run_jobs, read_case
from research.rapids import current, loom, course, delta
from . import arbor, trellis, motif, fanfare


def project(x):
    if x.ndim != 2 or x.shape[1] != 693 or not np.isfinite(x).all() or not len(x):
        raise ValueError("Invalid input feature table")
    full = x[:, truss.BURIED] + x[:, truss.EXPOSED]
    if np.max(np.abs(full - full[0])) > 1.0e-4 or np.any(x[:, truss.INACTIVE] != 0):
        raise ValueError("Score reduction identities fail")
    return np.ascontiguousarray(x[:, truss.COLUMNS])


def fit_score(gram, rhs):
    if gram.shape != (609, 609) or rhs.shape != (609,):
        raise ValueError("Need 609 independent variables")
    scale = np.maximum(gram.diagonal(), 0.04)
    scale[[truss.COLUMNS.index(v) for v in truss.BURIED]] *= 0.5
    w = solve(gram + 0.01 * np.diag(scale), rhs, assume_a="pos")
    if not np.isfinite(w).all():
        raise ValueError("Bad empirical fit")
    return w


def fit(kit, root, out, final=False):
    with Training(kit) as t:
        items, h = trellis.verified(t, root)
        records, search = loom.data(t, root / "reach", False)
        by_id = dict(zip(t.ids, items, strict=True))
        names = truss.schema(
            load(root / "shoal-fit.json")["names"] + h["code"]["columns"]
        )

        def measure(i):
            item = by_id[i]
            _, table = arbor.inputs(root, item, "rhythm")
            a, b, _ = item[0]["counts"]
            record = records[i]
            x = project(table[a : a + b])
            if len(x) != len(record.x):
                raise ValueError("Incomplete source")
            return current.preference(record, x, record.measured)

        eq = current.fold_equations(t, measure, len(names), final=final)
        splits = {0: (t.ids, [])} if final else dict(enumerate(t.folds, 1))
        models = {}
        for k, (f, c) in splits.items():
            g, b = eq[k]
            w = fit_score(g, b[:, 1])
            models[str(k)] = dict(fit=digest(f), check=digest(c), score=w.tolist())
        write(
            out,
            dict(
                data=t.provenance(),
                mode="all" if final else "folds",
                source=sha(__file__),
                method=sha(truss.__file__),
                models=models,
                input=digest(h),
                terms=names,
                targets=search,
            ),
        )
        print("Fitted", len(splits), "scores", len(names), "terms each", flush=True)


def predict(job):
    kit, root, a, b, prior, idx, model, out = job
    key = a[0]["id"]
    s = chemistry.prepare(*packet(kit).inputs(key))
    x, h = arbor.inputs(root, a, "rhythm")
    x2, h2 = arbor.inputs(root, b, "canopy")
    xyz = np.concatenate((x, x2))
    design = np.concatenate((h, h2))
    project(design)
    point, j = truss.choose(s, xyz, design, *model)
    old = read_case(root / "graft", prior)["xyz"][idx]
    return course.save(
        sluice.Clearance(s),
        out,
        key,
        prior["fold"],
        point[None],
        choice=j,
        change=float(np.sqrt(np.mean(np.sum((point - old) ** 2, axis=1)))),
    )


def models(t, root, file):
    table = load(file)
    old, h = trellis.verified(t, root)
    variables = truss.schema(
        load(root / "shoal-fit.json")["names"] + h["code"]["columns"]
    )
    if (
        table["mode"] != "folds"
        or table["source"] != sha(__file__)
        or table["method"] != sha(truss.__file__)
        or table["data"] != t.provenance()
        or table["terms"] != variables
        or table["input"] != digest(h)
    ):
        raise ValueError("Wrong score specification")
    correction, proof = motif.folds(t, root / "anchor", surface=root / "shoal-fit.json")
    votes, _ = fanfare.selectors(t, root)
    parameters = {}
    for k, (f, c) in enumerate(t.folds, 1):
        m = table["models"][str(k)]
        sel, lim = votes[k]["mixed"]
        if (
            m["fit"] != digest(f)
            or m["check"] != digest(c)
            or len(m["score"]) != 609
            or len(sel) != 84
            or lim != 5
        ):
            raise ValueError("Invalid model")
        parameters[k] = (m["score"], correction[k][1], sel)
    return (
        old,
        parameters,
        dict(
            score=digest(table),
            motion=proof,
            selector=fanfare.FITS,
            method=sha(truss.__file__),
            evaluator=sha(graft.__file__),
        ),
    )


def place(kit, root, file, out, workers):
    with Training(kit) as t:
        old, weights, stamps = models(t, root, file)
        new, m = trellis.verified(t, root, "canopy")
        previous, prior = delta.records(t, root / "graft")
        at = previous["names"].index("brace-mixed")
        folds = {i: k for k, (_, ids) in enumerate(t.folds, 1) for i in ids}
        jobs = []
        for i, a, b, r in zip(t.ids, old, new, prior, strict=True):
            if (
                not i == a[0]["id"] == b[0]["id"] == r["id"]
                or not folds[i] == r["fold"] == a[0]["fold"]
            ):
                raise ValueError("Unmatched training lists")
            jobs.append((kit, root, a, b, r, at, weights[folds[i]], out))
        out.mkdir(exist_ok=False)
        rows = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete placement set")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                models=stamps,
                extra=digest(m),
                control=digest(previous),
                names=["truss"],
                parameters={"truss": 999},
                jobs_sha256=digest(rows),
            ),
        )
        print(
            "Coordinate shifts over 0.01 A",
            sum(r["change"] > 0.01 for r in rows),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "file"):
        p.add_argument(n, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--place", type=Path)
    g.add_argument("--all-training", action="store_true")
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    if a.place:
        place(a.kit, a.root, a.file, a.place, a.workers)
    else:
        fit(a.kit, a.root, a.file, a.all_training)
