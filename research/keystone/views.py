"""Replay each scoring rule on identical, unfiltered candidates and write its winner."""

from pathlib import Path
import argparse
import numpy as np

from docking.tributary import eddy
from docking.rapids import ford, sluice, wick, jade
from research.tributary.kit import Training, digest, sha, load, write
from research.tributary.sample import run_jobs
from research.quartz import pools
from research.rapids import course
from . import anchor, energy, library, gyre


def ledger(t, root, fit, packed):
    jobs, meta = anchor.roster(t, root)
    table = load(packed / "manifest.json")
    archive = load(fit)
    if (
        archive["matrix"] != digest(table)
        or archive["names"] != table["names"]
        or archive["data"] != t.provenance()
        or archive["source"] != sha(gyre.__file__)
        or table["pools"] != meta["pools"]
        or table["identity"] != digest(t.ids)
    ):
        raise ValueError("Unmatched fit")
    refs = []
    for stage in pools.POOLS:
        _, terms, stamp = library.extra(t, root, stage, table["families"])
        if stamp != table["extra"][stage]:
            raise ValueError("Different feature observations")
        refs.append(terms)
    models = {}
    for k, (fit_ids, check) in enumerate(t.folds, 1):
        f = archive["folds"][str(k)]
        if f["fit"] != digest(fit_ids) or f["check"] != digest(check):
            raise ValueError("Unmatched fitting examples")
        models[k] = {}
        for key, model in f["models"].items():
            w = np.array(model["weights"])
            if (
                w.shape != (len(table["names"]),)
                or not np.isfinite(w).all()
                or model["parameters"] > 999
            ):
                raise ValueError("Unexpected linear model")
            if key in ("single", "relative") and any(
                w[table["names"].index(n)] != 0 for n in gyre.OMIT
            ):
                raise ValueError("Score depends on search annotations")
            models[k][key] = (w, model["intercept"])
    meta.update(fit=digest(archive), matrix=digest(table))
    return jobs, meta, models, list(zip(*refs, strict=True))


def finish(s, field, clearance, force, x):
    return wick.ease(s, clearance.retract(field.step(x, force, 1.0), 0.80), clearance)


def focus(s, xyz, z, field, guard, force, policy):
    modes = ford.Modes.select(s, xyz, z)
    if policy == "winner":
        return modes.points[0]
    if policy == "refine":
        j = 0
    elif policy == "density":
        j = modes.expected(1.05, 2.5).argmax()
    elif policy == "core":
        j = modes.expected(0.8, 2.0).argmax()
    elif policy == "broad":
        j = modes.expected(1.65, 3.0).argmax()
    elif policy == "prob":
        # Log of the posterior acts as a vote weight. Sum nearby belief,
        # saturating isolated high logits instead of exponentiating them.
        p = np.exp(-np.logaddexp(0.0, -z[modes.indices]))
        j = (np.exp(-0.5 * modes.d2 / 1.05**2) @ p).argmax()
    else:
        raise ValueError(policy)
    x = modes.mean(s, int(j), 1.25, 2.0)
    return finish(s, field, guard, force, x)


def control(s, xyz, x, req, field, guard):
    _, _, mean = jade.choose(s, ford.Modes.select(s, xyz, x @ req.rank), "local")
    v = finish(s, field, guard, req.force, mean)
    with np.load(req.root / "jasper" / (req.key + ".npz"), allow_pickle=False) as f:
        anchor.verify(v, f["xyz"][f["outer"] == req.fold][0])
    return v


def conditions(keys):
    return [
        (k, mode)
        for k in keys
        for mode in (
            ("winner", "refine", "density", "prob")
            if k in ("single", "relative")
            else ("refine", "density", "broad", "core")
        )
    ]


def predict(job):
    req, records, models, out = job
    s, xyz, x = pools.inputs(req)
    matrix = np.column_stack(
        [x, np.concatenate([library.read(req.key, rows) for rows in records])]
    )
    g = sluice.Clearance(s)
    f = eddy.Field(s)
    ans = [control(s, xyz, x, req, f, g)]
    scores = {k: matrix @ coef + intercept for k, (coef, intercept) in models.items()}
    for key, policy in conditions(models):
        ans.append(focus(s, xyz, scores[key], f, g, req.force, policy))
    return course.save(g, out, req.key, req.fold, np.stack(ans))


def run(kit, root, fit, packed, out, workers):
    with Training(kit) as t:
        requests, meta, models, refs = ledger(t, root, fit, packed)
        out.mkdir(exist_ok=False)
        names = ["jade", *[key + "-" + policy for key, policy in conditions(models[1])]]
        if any(list(v) != list(models[1]) for v in models.values()):
            raise ValueError("Different models across folds")
        jobs = [
            (r, entries, models[r.fold], out)
            for r, entries in zip(requests, refs, strict=True)
        ]
        rows = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete predictions")
        write(
            out / "manifest.json",
            dict(
                **meta,
                names=names,
                source=sha(__file__),
                control=sha(energy.__file__),
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for col in ("kit", "root", "fit", "packed", "out"):
        p.add_argument(col, type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
