"""Test whether the compact contact terms and orientation scores work together.

Use only the existing permitted training fits. All variants share the same
searches, ligand shapes, motion and final clearance rules. The transferred
selector sees the same measurements used to fit it on shorter lists.
"""

import argparse
from pathlib import Path
import numpy as np
from docking.keystone import graft, filament
from docking.tributary import chemistry, eddy
from docking.rapids import sluice
from research.rapids import course, delta
from research.tributary.kit import Training, sha, digest, write
from research.tributary.sample import packet, run_jobs, read_case
from . import arbor, trellis, refraction, anchor, motif, fanfare

METHODS = ("strong", "bond", "network", "clusters", "brace")


def predict(job):
    kit, root, a, b, prev, index, raw, model, rules, out = job
    i = a[0]["id"]
    s = chemistry.prepare(*packet(kit).inputs(i))
    p, f, g = s.native(), eddy.Field(s), sluice.Clearance(s)
    xyz, x = arbor.inputs(root, a, "rhythm")
    pos, v = arbor.inputs(root, b, "canopy")
    xyz = np.concatenate((xyz, pos))
    design = np.concatenate((x, v))
    weights, force = raw
    previous = read_case(root / "bower", prev)["xyz"]
    chosen = []
    ids = []
    for k, j in zip(METHODS, index, strict=True):
        rank = np.pad(weights["shell-tight"], (0, 84)) if k == "strong" else model[k]
        fixed, features, labels = graft.table(s, p, f, g, xyz, design, rank, force)
        anchor.verify(fixed[0], previous[j])
        picks = [0] + [
            filament.pick(features, labels, w, limit) for w, limit in rules.values()
        ]
        chosen.extend(fixed[picks])
        ids.extend(picks)
    return course.save(g, out, i, prev["fold"], np.stack(chosen), choices=ids)


def run(kit, root, out, workers):
    with Training(kit) as t:
        old, models, n, proof = arbor.verified(t, root, root / "arbor-fit.json")
        new, m = trellis.verified(t, root, "canopy")
        controls, prior = delta.records(t, root / "bower")
        if controls["models"] != proof or controls["extra"] != digest(m):
            raise ValueError("Different earlier experiment")
        index = [controls["names"].index("six-" + k) for k in METHODS]
        weights, identity = motif.folds(
            t, root / "anchor", surface=root / "shoal-fit.json"
        )
        rules, costs = refraction.coefficients(t, root)
        n["strong"] = 915
        params = fanfare.expand({k: n[k] for k in METHODS}, costs)
        if max(params.values()) > 2000:
            raise ValueError("Coefficient cap")
        assigned = {i: k for k, (_, ids) in enumerate(t.folds, 1) for i in ids}
        jobs = []
        for i, a, b, r in zip(t.ids, old, new, prior, strict=True):
            k = assigned[i]
            if not (
                i == a[0]["id"] == b[0]["id"] == r["id"]
                and k == a[0]["fold"] == r["fold"]
            ):
                raise ValueError("Mismatched six-search rows")
            jobs.append(
                (kit, root, a, b, r, index, weights[k], models[k], rules[k], out)
            )
        out.mkdir(exist_ok=False)
        rows = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in rows] != t.ids or any(
            r["poses"] != len(params) for r in rows
        ):
            raise ValueError("Missing predictions")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                method=sha(graft.__file__),
                energy=proof,
                control=digest(controls),
                reference=identity,
                choices=refraction.PRIOR,
                selectors=fanfare.FITS,
                names=list(params),
                parameters=params,
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=20)
    run(**vars(p.parse_args()))
