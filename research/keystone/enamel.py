"""Enamel. Compare contact areas on either partner or on both together."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
from docking.tributary import chemistry, eddy
from docking.rapids import sluice
from research.rapids import current, course
from research.quartz import pools
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet, read_jobs, run_jobs, read_case
from research.tributary import flint, training
from . import anchor, intaglio, motif, views

TRIALS = {
    "ligand": (list(range(609)), 0.01),
    "receptor": ([*range(465), *range(609, 693)], 0.01),
    "both": (list(range(693)), 0.01),
    "stable": (list(range(693)), 0.03),
    "rigid": ([*range(431), *range(465, 693)], 0.03),
    "burial": ([*range(609), *range(609, 645), *range(681, 693)], 0.01),
    "contact": ([*range(609), *range(645, 693)], 0.01),
}
BRANCHES = ("reach", "shared")


def read(root, item):
    r, h = item
    a = read_case(root / "rhythm", r)
    b = read_case(root / "intaglio", h)
    x = np.column_stack([a["x"][:, :609], b["x"]])
    if x.shape != (r["poses"], 693) or not np.isfinite(x).all():
        raise ValueError("Unmatched feature inputs")
    return a["xyz"], x


def solve(mode):
    def observe(i):
        x, d, n, w = _data[i]
        if mode == "reach":
            j = slice(n[0], n[0] + n[1])
            x, d = x[j], d[j]
        if not len(x) or len(d) != len(x) or not np.isfinite(d).all():
            raise ValueError("Unmatched fit inputs")
        z = training.target(d)
        target = (z - z.mean()) / max(0.075, z.std())
        unit = np.sqrt(w)
        quality = np.exp(min(0.0, 0.86 * (2.5 - d.min())))
        return (
            x - x.mean(0),
            target[:, None],
            np.full(len(x), unit * quality / len(x)),
            unit,
        )

    eq = current.fold_equations(_t, observe, 693)
    models = {}
    for k, (fit, held) in enumerate(_t.folds, 1):
        gram, rhs = eq[k]
        for name, (cols, r) in TRIALS.items():
            n = 306 + len(cols)
            beta = flint.solve_score((gram, rhs[:, 0]), r, cols)[cols]
            if not np.isfinite(beta).all() or n > 999:
                raise ValueError("Invalid energy")
            v = models.setdefault(
                mode + "-" + name,
                dict(parameters=n, columns=cols, regularizer=r, folds={}),
            )
            v["folds"][str(k)] = dict(
                fit=digest(fit), check=digest(held), weights=beta.tolist()
            )
    print("Fitted", mode, flush=True)
    return models


def train(kit, root, fit):
    global _data, _t
    with Training(kit) as _t:
        items, m = intaglio.verified(_t, root)
        dist, refs = pools.targets(_t, root, ("first", "reach", "folio"))
        _data = {}
        for i, item in zip(_t.ids, items, strict=True):
            _, x = read(root, item)
            _data[i] = (
                x.astype("f", copy=False),
                dist[i],
                item[0]["counts"],
                _t.data.rows[i]["weight"],
            )
        print("Collected", len(items), "cases", flush=True)
        with ProcessPoolExecutor(
            len(BRANCHES), mp_context=multiprocessing.get_context("fork")
        ) as pool:
            models = {
                k: v for group in pool.map(solve, BRANCHES) for k, v in group.items()
            }
        write(
            fit,
            dict(
                data=_t.provenance(),
                source=sha(__file__),
                terms=digest(m),
                targets=refs,
                models=models,
            ),
        )


def predict(job):
    kit, root, item, prior, ix, params, models, out = job
    key = item[0]["id"]
    system = chemistry.prepare(*packet(kit).inputs(key))
    f, g = eddy.Field(system), sluice.Clearance(system)
    rank, force = params
    xyz, x = read(root, item)

    def choose(z):
        return views.focus(system, xyz, z, f, g, force, "density")

    base = choose(np.ascontiguousarray(x[:, :609]) @ rank["shell-tight"])
    anchor.verify(base, read_case(root / "dovetail", prior)["xyz"][ix])
    chosen = [base]
    for v in models.values():
        chosen.append(choose(x @ v))
    return course.save(g, out, key, prior["fold"], np.stack(chosen))


def place(kit, root, fit, out, workers):
    with Training(kit) as t:
        items, m = intaglio.verified(t, root)
        weights, ref = motif.folds(t, root / "anchor", surface=root / "shoal-fit.json")
        r = load(fit)
        old = load(root / "dovetail/manifest.json")
        prior = read_jobs(root / "dovetail")
        if (
            r["data"] != t.provenance()
            or r["source"] != sha(__file__)
            or r["terms"] != digest(m)
            or old["data"] != t.provenance()
            or old["jobs_sha256"] != digest(prior)
            or [q["id"] for q in prior] != t.ids
        ):
            raise ValueError("Changed energy")
        base = old["names"].index("strong")
        parameters = {"strong": 915}
        models = {}
        for k, (train_ids, held) in enumerate(t.folds, 1):
            models[k] = {}
            for name, fields in r["models"].items():
                saved = fields["folds"][str(k)]
                cols, reg = TRIALS[name.split("-")[1]]
                v = np.asarray(saved["weights"])
                if (
                    saved["fit"] != digest(train_ids)
                    or saved["check"] != digest(held)
                    or v.shape != (len(cols),)
                    or reg != fields["regularizer"]
                    or cols != fields["columns"]
                    or len(cols) + 306 != fields["parameters"]
                    or not np.isfinite(v).all()
                ):
                    raise ValueError("Unverified split or terms")
                z = np.zeros(693)
                z[cols] = v
                models[k][name] = z
                parameters[name] = len(v) + 306
        jobs = [
            (kit, root, it, p, base, weights[p["fold"]], models[p["fold"]], out)
            for it, p in zip(items, prior, strict=True)
        ]
        out.mkdir(exist_ok=False)
        rows = run_jobs(jobs, predict, out, workers)
        if [d["id"] for d in rows] != t.ids:
            raise ValueError("Missing placements")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                initial=ref,
                control=digest(old),
                fit=digest(r),
                names=list(parameters),
                parameters=parameters,
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "fit"):
        p.add_argument(k, type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    if a.place:
        place(a.kit, a.root, a.fit, a.place, a.workers)
    else:
        train(a.kit, a.root, a.fit)
