"""Transfer fit-only Braid and Optic coefficients to new search configurations.

Generate predictions from the three allowed inputs. Replay the original winner
to confirm that adding a second stage has left its candidate pose unchanged.
"""

import argparse
from pathlib import Path

import numpy as np

from docking.keystone import dovetail, filament
from docking.rapids import sluice
from docking.tributary import chemistry, eddy
from research.rapids import course
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet, read_case, read_jobs, run_jobs
from . import anchor, atlas, motif

FITS = {
    "braid": "162f7a9db75027e543bb1ed223bb548819bb3adb4d3a73c91b14ae760889413d",
    "optic": "651fb8cf39f55b4ed6738f08ed715b48c6c09a626794da9e1b824eb241642552",
}
STYLES = {
    "ridge": ("braid", "contact-ridge-5-0.5"),
    "pair": ("braid", "contact-pair-9-0.5"),
    "mixed": ("optic", "mixed-duel-5"),
    "layers": ("optic", "layers-pair-9"),
}
METHODS = (
    "surface-three",
    "surface-all",
    "cover-all",
    "surface-twice",
    "surface-plus-folio",
)


def selectors(t, folder):
    models = {}
    for key, expected in FITS.items():
        bundle = load(folder / key / "fits.json")
        if digest(bundle) != expected or bundle["train"] != t.provenance():
            raise ValueError("Unexpected fold selector")
        models[key] = bundle["models"]
    splits = {k: {} for k in range(1, 6)}
    counts = {}
    for name, (source, tag) in STYLES.items():
        m = models[source][tag]
        counts[name] = m["parameters"] - 915
        for fold, rules in splits.items():
            weights = m["coefficients"][str(fold)]
            if len(weights) != counts[name] or set(weights) != {
                "switch",
                *m["columns"],
            }:
                raise ValueError("Unexpected model size")
            rules[name] = (weights, m["settings"]["limit"])
    return splits, counts


def expand(names, counts):
    result = {}
    for name, n in names.items():
        result[name] = n
        for rule, cost in counts.items():
            result[name + "-" + rule] = n + cost
    return result


def predict(task):
    kit, root, r, prior, ref, model, rules, out = task
    key = r["id"]
    s = chemistry.prepare(*packet(kit).inputs(key))
    p, f, g = s.native(), eddy.Field(s), sluice.Clearance(s)
    data = read_case(root / "atlas", r)
    expected = read_case(root / "motif", prior)["xyz"]
    rank, force = model
    origin = motif.membership(r["counts"])
    coords, chosen = [], []
    for name, j in zip(METHODS, ref, strict=True):
        term, parts = motif.TRIALS[name]
        keep = motif.subset(origin, parts)
        xyz = data["xyz"][keep]
        x = np.ascontiguousarray(data["x"][keep])
        poses, features, terms, _, _ = dovetail.table(
            s, p, f, g, xyz, x, rank[term], force
        )
        anchor.verify(poses[0], expected[j])
        opts = [0] + [filament.pick(features, terms, v, m) for v, m in rules.values()]
        coords.extend(poses[opts])
        chosen.extend(opts)
    return course.save(g, out, key, prior["fold"], np.stack(coords), choices=chosen)


def run(kit, root, out, workers):
    with Training(kit) as t:
        r, meta = atlas.verified(t, root, root / "atlas")
        fields, proof = motif.folds(t, root / "fits")
        selectors_by_fold, sizes = selectors(t, root / "fits")
        history = load(root / "motif/manifest.json")
        old = read_jobs(root / "motif")
        fold = {i: k for k, (_, held) in enumerate(t.folds, 1) for i in held}
        if (
            history["inputs"] != digest(meta)
            or history["data"] != t.provenance()
            or history["source"] != sha(motif.__file__)
            or history["terms"] != proof
            or history["jobs_sha256"] != digest(old)
            or [(v["id"], v["fold"]) for v in old] != [(i, fold[i]) for i in t.ids]
            or history["names"] != list(motif.TRIALS)
        ):
            raise ValueError("Changed search results")
        ref = [history["names"].index(name) for name in METHODS]
        params = expand(
            {n: proof["parameters"][motif.TRIALS[n][0]] for n in METHODS}, sizes
        )
        tasks = [
            (
                kit,
                root,
                row,
                base,
                ref,
                fields[fold[i]],
                selectors_by_fold[fold[i]],
                out,
            )
            for i, row, base in zip(t.ids, r, old, strict=True)
        ]
        out.mkdir(exist_ok=False)
        logs = run_jobs(tasks, predict, out, workers)
        if [v["id"] for v in logs] != t.ids or any(
            q["poses"] != len(params) for q in logs
        ):
            raise ValueError("Missing predictions")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                method=sha(filament.__file__),
                table=sha(dovetail.__file__),
                selections=FITS,
                control=digest(history),
                names=list(params),
                parameters=params,
                jobs_sha256=digest(logs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
