"""Replay cross-fitted winners with and without projected physical corrections."""

import argparse
from pathlib import Path

import numpy as np
from docking.rapids import sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import (
    packet,
    read_case,
    validate_store,
    run_jobs,
    numeric_save,
)
from . import loom, retract

STEPS = ("initial", "shift", "repeat")


def proposal(case, xyz, field, guard, beta, steps):
    modes = {"initial": xyz}
    if "safe" in steps:
        modes["safe"] = guard.retract(xyz, 0.80)
    if "shift" in steps or "repeat" in steps:
        modes["shift"] = guard.retract(field.step(xyz, beta, 1.0), 0.80)
    if "repeat" in steps:
        modes["repeat"] = guard.retract(field.step(modes["shift"], beta, 1.0), 0.80)
    if "half" in steps:
        modes["half"] = guard.retract(field.step(xyz, beta, 0.5), 0.80)
    if "free" in steps:
        modes["free"] = field.step(xyz, beta, 1.0)
    return np.stack([modes[k] for k in steps])


def save(guard, folder, key, fold, positions, **info):
    flags = [bool(guard.gap(x) >= 0.75) for x in positions]
    fp = numeric_save(folder / (key + ".npz"), xyz=positions)
    return dict(
        id=key, fold=fold, poses=len(positions), sha256=fp, steric=flags, **info
    )


def process(job):
    kit, base, dest, headers, steps, fold, indices, weights = job
    t = packet(kit)
    i = headers[0][1]["id"]
    if not all(r["id"] == i for _, r in headers):
        raise ValueError("Case mismatch")
    system = chemistry.prepare(*t.inputs(i))
    field = eddy.Field(system)
    guard = sluice.Clearance(system)
    coords = np.concatenate(
        [read_case(base / path, row)["xyz"] for path, row in headers]
    )
    if not all(0 <= k < len(coords) for k in indices):
        raise ValueError("Invalid winner index")
    saved = {
        k: proposal(system, coords[k], field, guard, weights, steps)
        for k in sorted(set(indices))
    }
    return save(
        guard, dest, i, fold, np.concatenate([saved[j] for j in indices]), picks=indices
    )


def sources(t, base, folder, methods):
    record, models = loom.checked_fits(t, folder, methods)
    headers = []
    for pool, info in zip(record["pools"], record["lineage"], strict=True):
        meta, rows = validate_store(base / pool, t)
        if (
            digest(meta) != info["pool"]
            or digest([r["sha256"] for r in rows]) != info["coordinates"]
        ):
            raise ValueError("Unrelated pool")
        headers.append([(pool, r) for r in rows])
    folds = {case: k for k, (_, check) in enumerate(t.folds, 1) for case in check}
    weights = retract.load_shifts(t, base)
    details = dict(
        data=t.provenance(),
        selection=digest(record),
        eddy=digest(load(base / "eddy/manifest.json")),
        clearance=sha(sluice.__file__),
        field=sha(eddy.__file__),
        methods=methods,
    )
    return models, list(zip(*headers, strict=True)), folds, weights, details


def run(kit, base, folder, dest, methods=None, steps=STEPS, workers=5):
    if not methods:
        methods = list(load(folder / "manifest.json")["terms"])
    with Training(kit) as t:
        models, headers, folds, weights, details = sources(t, base, folder, methods)
        names = [f"{name}.{stage}" for name in methods for stage in steps]
        if not names or len(names) != len(set(names)):
            raise ValueError("Expected distinct candidates")
        dest.mkdir(exist_ok=False)
        jobs = [
            (
                kit,
                base,
                dest,
                header,
                steps,
                folds[i],
                [models[name]["predictions"][i] for name in methods],
                weights[folds[i]],
            )
            for i, header in zip(t.ids, headers, strict=True)
        ]
        saved = run_jobs(jobs, process, dest, workers)
        if [r["id"] for r in saved] != t.ids:
            raise ValueError("Partial replay")
        write(
            dest / "manifest.json",
            dict(
                **details, source=sha(__file__), names=names, jobs_sha256=digest(saved)
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "base", "folder", "dest"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--methods", nargs="+")
    p.add_argument(
        "--steps", nargs="+", choices=(*STEPS, "free", "safe", "half"), default=STEPS
    )
    args = p.parse_args()
    run(**vars(args))
