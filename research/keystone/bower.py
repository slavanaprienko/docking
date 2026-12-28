"""Compare Trellis ablations on identical three- and six-search candidate sets."""

from pathlib import Path
import argparse
import numpy as np
from docking.tributary import chemistry, eddy
from docking.rapids import sluice
from research.rapids import course, delta
from research.tributary.kit import Training, digest, write, sha
from research.tributary.sample import read_case, run_jobs, packet
from . import arbor, motif, views, trellis, anchor


def predict(job):
    kit, root, a, b, prior, index, weights, model, out = job
    i = a[0]["id"]
    s = chemistry.prepare(*packet(kit).inputs(i))
    f, g = eddy.Field(s), sluice.Clearance(s)
    xyz, x = arbor.inputs(root, a, "rhythm")
    u, v = arbor.inputs(root, b, "canopy")
    coords = np.concatenate((xyz, u))
    table = np.concatenate((x, v))
    rank, force = weights
    control = read_case(root / "crown", prior)["xyz"]
    chosen = []
    for idx, stop in zip(index, (len(x), len(table)), strict=True):
        block = table[:stop]
        base = np.ascontiguousarray(block[:, :609]) @ rank["shell-tight"]

        def choice(z):
            return views.focus(s, coords[:stop], z, f, g, force, "density")

        top = choice(base)
        anchor.verify(top, control[idx])
        chosen.append(top)
        chosen.extend(choice(block @ w) for w in model.values())
    return course.save(g, out, i, prior["fold"], np.stack(chosen))


def run(kit, root, out, workers):
    with Training(kit) as t:
        old, models, cost, stamp = arbor.verified(t, root, root / "arbor-fit.json")
        new, m = trellis.verified(t, root, "canopy")
        controls, prior = delta.records(t, root / "crown")
        index = [controls["names"].index("surface-" + k) for k in ("original", "six")]
        weights, proof = motif.folds(
            t, root / "anchor", surface=root / "shoal-fit.json"
        )
        assigned = {i: k for k, (_, ids) in enumerate(t.folds, 1) for i in ids}
        params = {
            arm + "-" + name: n
            for arm in ("three", "six")
            for name, n in {"strong": 915, **cost}.items()
        }
        jobs = []
        for i, a, b, r in zip(t.ids, old, new, prior, strict=True):
            k = assigned[i]
            if not (
                i == a[0]["id"] == b[0]["id"] == r["id"]
                and k == a[0]["fold"] == r["fold"]
                and list(models[k]) == list(cost)
            ):
                raise ValueError("Changed training rows or rules")
            jobs.append((kit, root, a, b, r, index, weights[k], models[k], out))
        out.mkdir(exist_ok=False)
        rows = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in rows] != t.ids or any(
            r["poses"] != len(params) for r in rows
        ):
            raise ValueError("Incomplete controls")
        write(
            out / "manifest.json",
            dict(
                source=sha(__file__),
                data=t.provenance(),
                models=stamp,
                reference=proof,
                control=digest(controls),
                extra=digest(m),
                names=list(params),
                parameters=params,
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=18)
    run(**vars(p.parse_args()))
