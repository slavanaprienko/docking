"""Ablate budget, multi-start consensus and local pose averaging on check folds."""

import argparse
from pathlib import Path
from functools import lru_cache

import numpy as np
from docking.rapids import brim, cairn, ford, sluice
from docking.tributary import chemistry, eddy, observables
from research.tributary import training
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import (
    packet,
    read_case,
    run_jobs,
    validate_store,
    search_sources,
)
from . import course

NAMES = (
    "top",
    "refine",
    "broad",
    "narrow",
    "strong",
    "density",
    "average",
    "near",
    "both",
    "local",
    "double",
)


def resolve(system, modes, weights):
    poses = modes.points
    field = eddy.Field(system)
    guard = sluice.Clearance(system)

    @lru_cache(None)
    def step(j):
        return guard.retract(field.step(poses[j], weights, 1.0), 0.80)

    def select(*args):
        return int(modes.expected(*args).argmax())

    broad = select(1.65, 1.5)
    narrow = select(1.05, 2.5)
    strong = select(1.65, 3.5)
    corrected = select(1.65, 2.0, 0.65)
    mean = modes.mean(system, 0, 1.75, 1.6)
    neighborhood = modes.mean(system, broad, 1.65, 1.5)
    positions = np.stack(
        [
            poses[0],
            step(0),
            step(broad),
            step(narrow),
            step(strong),
            step(corrected),
            guard.retract(mean, 0.80),
            guard.retract(field.step(mean, weights, 1.0), 0.80),
            guard.retract(field.step(neighborhood, weights, 1.0), 0.80),
            guard.retract(
                field.step(modes.mean(system, narrow, 1.25, 2.0), weights, 1.0), 0.80
            ),
            guard.retract(field.step(step(0), weights, 1.0), 0.80),
        ]
    )
    return positions, guard


def process(job):
    kit, base, dest, headers, fold, beta, setting, weights, expected = job
    key = headers[0][1]["id"]
    if any(
        row["id"] != key or other["id"] != key or row["sha256"] != other["pool_sha256"]
        for _, row, other in headers
    ):
        raise ValueError("Misaligned alternatives")
    s = chemistry.prepare(*packet(kit).inputs(key))
    coords = np.concatenate(
        [read_case(base / path, h)["xyz"] for path, h, _ in headers]
    )
    x = np.concatenate(
        [read_case(base / (path + "-x"), h)["x"] for path, _, h in headers]
    )
    scheme, scale, _, _ = setting
    if scheme not in ("reduced", "control"):
        raise ValueError("Choose the aggregate or detailed atom-pair design")
    base_x = cairn.reduce_pairs(x) if scheme == "reduced" else x[:, brim.columns()]
    scores = brim.relative(base_x, scale) @ beta
    if expected is not None and int(scores.argmax()) != expected:
        raise ValueError("Winner differs from cross-fitted selection")
    modes = ford.Modes.select(s, coords, scores)
    result, guard = resolve(s, modes, weights)
    return course.save(guard, dest, key, fold, result, first=int(modes.indices[0]))


def run(kit, base, folder, dest, method, pools, workers):
    with Training(kit) as t:
        models, _, folds, weights, details = course.sources(t, base, folder, [method])
        model = models[method]
        matches = load(folder / "manifest.json")["pools"] == pools
        if len(set(pools)) != len(pools):
            raise ValueError("Repeated pool")
        headers = []
        lineage = []
        for name in pools:
            root = base / name
            pool, raw = validate_store(root, t)
            features, feat = training.checked_table(base / (name + "-x"), t, pool, raw)
            if (
                pool["fitted"]
                or features["features"] != observables.names()
                or features["machine"]["source"] != search_sources()
            ):
                raise ValueError("Unverified search or feature code")
            headers.append([(name, h, j) for h, j in zip(raw, feat, strict=True)])
            lineage.append(
                dict(name=name, pool=digest(pool), features=digest(features))
            )
        dest.mkdir(exist_ok=False)
        jobs = []
        for i, header in zip(t.ids, zip(*headers, strict=True), strict=True):
            fold = folds[i]
            beta = np.array(model["folds"][str(fold)]["coefficients"])
            jobs.append(
                (
                    kit,
                    base,
                    dest,
                    header,
                    fold,
                    beta,
                    model["setting"],
                    weights[fold],
                    model["predictions"][i] if matches else None,
                )
            )
        saved = run_jobs(jobs, process, dest, workers)
        if [r["id"] for r in saved] != t.ids:
            raise ValueError("Incomplete checks")
        write(
            dest / "manifest.json",
            dict(
                **details,
                source=sha(__file__),
                inference=sha(ford.__file__),
                names=NAMES,
                jobs_sha256=digest(saved),
                lineage=lineage,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "base", "folder", "dest"):
        p.add_argument(n, type=Path)
    p.add_argument("method")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pools", nargs="+", required=True)
    run(**vars(p.parse_args()))
