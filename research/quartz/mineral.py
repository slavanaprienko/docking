"""Evaluate Mica without labels, with Jade's averaging and final force step."""

import argparse
from pathlib import Path
import numpy as np

from docking.rapids import cairn, ford, jade, sluice, wick
from docking.tributary import eddy
from research.rapids import course
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_case, read_jobs, run_jobs
from . import mica, pools

METHODS = ("jade", "atom", "context", "mica", "coherent", "tail")


def contributions(features, types, beta):
    if beta.shape != (mica.WIDTH, len(mica.LABELS)) or not np.isfinite(beta).all():
        raise ValueError("Wrong local energy")
    x = mica.channels(features)
    group = cairn.LIG_GROUP[types]
    v = np.empty((*x.shape[:2], beta.shape[1]))
    for k in np.unique(group):
        v[:, group == k, :] = x[:, group == k, :] @ beta[mica.columns(k)]
    return v - v.mean(axis=0)


def scores(original, local):
    mean = local.mean(axis=1)
    # Penalize the least well placed quarter of the atoms. Compare to a simple
    # average and the independent assignment of the same 300 coefficients.
    tail = np.sort(local[:, :, 0], axis=1)[:, : max(1, local.shape[1] // 4)].mean(1)
    p = mean[:, 0]
    q = mean[:, 1]

    def combine(y):
        scale = max(0.05, original.std()) / max(0.05, y.std())
        return original + y * scale / 3.0

    return (original, p, q, combine(p), combine(q), combine(0.7 * p + 0.3 * tail))


def predict(job):
    req, atoms, beta, ref, out = job
    system, xyz, x = pools.inputs(req)
    fields = [
        read_case(req.root / (n + "-atom"), a)
        for n, a in zip(pools.POOLS, atoms, strict=True)
    ]
    if any(
        a["id"] != req.key or not np.array_equal(pack["types"], system.ligand[:, 3])
        for a, pack in zip(atoms, fields, strict=True)
    ):
        raise ValueError("Wrong ligand ordering")
    local = contributions(
        np.concatenate([p["x"] for p in fields]), fields[0]["types"], beta
    )
    guard = sluice.Clearance(system)
    force = eddy.Field(system)

    def final(w):
        modes = ford.Modes.select(system, xyz, w)
        _, _, mean = jade.choose(system, modes, "local")
        return wick.ease(
            system, guard.retract(force.step(mean, req.force, 1.0), 0.80), guard
        )

    poses = np.stack([final(w) for w in scores(x @ req.rank, local)])
    if ref["id"] != req.key or not np.array_equal(
        poses[0], read_case(req.root / "paired-ring", ref)["xyz"][0]
    ):
        raise ValueError("Baseline changed")
    return course.save(guard, out, req.key, req.fold, poses)


def run(kit, root, out, workers):
    with Training(kit) as t:
        requests, meta = pools.roster(t, root)
        data = [mica.roster(t, root, name) for name in pools.POOLS]
        fitted = load(root / "mica.json")
        if (
            fitted["data"] != t.provenance()
            or fitted["input"] != data[1][2]
            or fitted["sha256"] != digest(fitted["models"])
            or fitted["source"] != sha(mica.__file__)
            or fitted["count"] != mica.WIDTH
            or fitted["count"] + 679 >= 1000
            or fitted["ridge"] != mica.RIDGE
        ):
            raise ValueError("Wrong weights")
        coefs = {}
        for k, (fit, check) in enumerate(t.folds, 1):
            f = fitted["models"][str(k)]
            if f["fit"] != digest(fit) or f["check"] != digest(check):
                raise ValueError("Different fold")
            coefs[k] = np.asarray([f["weights"][n] for n in mica.LABELS]).T
        previous = read_jobs(root / "paired-ring")
        atoms = zip(*[a[1] for a in data], strict=True)
        jobs = [
            (r, records, coefs[r.fold], ref, out)
            for r, records, ref in zip(requests, atoms, previous, strict=True)
        ]
        out.mkdir(exist_ok=False)
        rows = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete training set")
        write(
            out / "manifest.json",
            dict(
                **meta,
                names=METHODS,
                source=sha(__file__),
                jobs_sha256=digest(rows),
                inputs=[a[2] for a in data],
                coefficients=digest(fitted),
                counts=dict(zip(METHODS, [679, 606, 606, 979, 979, 979], strict=True)),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=8)
    run(**vars(p.parse_args()))
