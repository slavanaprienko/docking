"""Compare the effect of the motion objective on the same chosen orientation."""

import argparse
from pathlib import Path
import numpy as np
from docking.tributary import eddy
from docking.rapids import jade, sluice, ford, wick
from docking.keystone import isobar as field
from research.tributary.kit import Training, load, write, digest, sha
from research.tributary.sample import run_jobs
from research.rapids import course
from research.quartz import pools
from . import isobar, anchor, views


def verified(t, root):
    m = load(root / "isobar-fit.json")
    if (
        m["data"] != t.provenance()
        or m["source"] != sha(isobar.__file__)
        or m["input"] != digest(load(root / "isobar/manifest.json"))
        or m["method"] != sha(field.__file__)
    ):
        raise ValueError("Wrong motion model")
    weights = {}
    for k, (fit, check) in enumerate(t.folds, 1):
        a = m["folds"][str(k)]
        if a["fit"] != digest(fit) or a["check"] != digest(check):
            raise ValueError("Motion assignments")
        weights[k] = {}
        for label, spec in a["models"].items():
            v = np.array(spec["coefficients"])
            if (
                not np.isfinite(v).all()
                or v.size != spec["parameters"]
                or v.shape != ((3, 306) if label.startswith("split") else (306,))
            ):
                raise ValueError("Invalid motion model")
            weights[k][label] = v
    return weights, digest(m)


def conditions(m):
    return [(k, s) for k in m for s in (1.0, 1.5)]


def predict(job):
    req, weights, out = job
    s, xyz, x = pools.inputs(req)
    g = sluice.Clearance(s)
    f = eddy.Field(s)
    _, _, mean = jade.choose(s, ford.Modes.select(s, xyz, x @ req.rank), "local")
    base = views.control(s, xyz, x, req, f, g)
    candidates = [base]
    for k, scale in conditions(weights):
        moved = field.correct(f, mean, weights[k], scale)
        candidates.append(wick.ease(s, g.retract(moved, 0.80), g))
    return course.save(g, out, req.key, req.fold, np.stack(candidates))


def run(kit, root, out, workers):
    with Training(kit) as t:
        requests, meta = anchor.roster(t, root)
        weights, stamp = verified(t, root)
        out.mkdir(exist_ok=False)
        names = ["jade", *[k + "-" + str(s) for k, s in conditions(weights[1])]]
        rows = run_jobs(
            [(r, weights[r.fold], out) for r in requests], predict, out, workers
        )
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete predictions")
        write(
            out / "manifest.json",
            dict(
                **meta,
                names=names,
                source=sha(__file__),
                fit=stamp,
                parameters={
                    k + "-" + str(s): 373 + int(weights[1][k].size)
                    for k, s in conditions(weights[1])
                },
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=8)
    run(**vars(p.parse_args()))
