"""Test equal search weights and reproduction of a pose in separate searches.

A held-out pose competes only with alternatives for its own ligand and
receptor. The folded energy and force are identical to those used by Ford.
"""

import argparse
from pathlib import Path

import numpy as np
from docking.rapids import cairn, ford, sluice
from docking.tributary import chemistry, eddy, observables
from research.tributary import training
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import (
    packet,
    validate_store,
    read_case,
    run_jobs,
    search_sources,
)
from . import course

NAMES = ("pooled", "balanced", "agreement", "broad", "prior")


def assemble(system, coords, scores):
    if len(coords) < 2 or len(coords) != len(scores):
        raise ValueError("Need at least two searches")
    positions = []
    parts = []
    for x, z in zip(coords, scores, strict=True):
        idx = np.argsort(-z, kind="stable")[:32]
        if len(x) != len(z) or not len(idx) or not np.isfinite(z).all():
            raise ValueError("Invalid pool")
        positions.append(x[idx])
        mass = np.exp(
            np.maximum(-80.0, 2.5 * (z[idx] - z[idx[0]]) / max(0.05, np.std(z)))
        )
        parts.append(mass / mass.sum())
    xyz = np.concatenate(positions)
    d2 = ford.pair_distances(xyz, system.symmetry)
    weight = np.log(np.concatenate(parts))
    groups = np.repeat(np.arange(len(parts)), [len(w) for w in parts])
    return ford.Modes(xyz, np.arange(len(xyz)), weight, d2), groups


def alternatives(system, coords, scores, beta):
    pooled = ford.Modes.select(system, np.concatenate(coords), np.concatenate(scores))
    j = int(pooled.expected(1.05, 2.5).argmax())
    modes, groups = assemble(system, coords, scores)
    weight = modes.weights(1.0)

    def mean(width, contrast):
        kernel = np.exp(-0.5 * modes.d2 / width**2)
        votes = np.column_stack(
            [kernel[:, groups == k] @ weight[groups == k] for k in range(len(coords))]
        )
        # Compare the sum of support to the soft intersection of all searches.
        total = votes.sum(axis=1)
        replicate = len(coords) * np.exp(np.log(0.01 + votes).mean(axis=1))
        mass = (1.0 - contrast) * total + contrast * replicate
        return modes.mean(system, int(mass.argmax()), 1.25, 0.8)

    distributed = pooled.mean(
        system, int(pooled.expected(1.5, 2.0).argmax()), 1.25, 2.0
    )
    options = [
        pooled.mean(system, j, 1.25, 2.0),
        mean(1.05, 0.0),
        mean(1.05, 1.0),
        mean(1.65, 0.75),
        distributed,
    ]
    guard = sluice.Clearance(system)
    field = eddy.Field(system)
    xyz = np.stack([guard.retract(field.step(x, beta, 1.0), 0.80) for x in options])
    return guard, xyz


def process(job):
    kit, base, out, rows, fold, score, force = job
    key = rows[0][1]["id"]
    system = chemistry.prepare(*packet(kit).inputs(key))
    coords = []
    scores = []
    for name, r, s in rows:
        if key != r["id"] or key != s["id"] or s["pool_sha256"] != r["sha256"]:
            raise ValueError("Changed inputs")
        coords.append(read_case(base / name, r)["xyz"])
        raw = read_case(base / (name + "-x"), s)["x"]
        scores.append(cairn.reduce_pairs(raw) @ score)
    guard, poses = alternatives(system, coords, scores, force)
    return course.save(guard, out, key, fold, poses)


def run(kit, base, out, pools, workers):
    out.mkdir(exist_ok=False)
    if len(set(pools)) != len(pools):
        raise ValueError("Repeated search")
    with Training(kit) as t:
        method = "reduced-raw-0.03-registered"
        fits, _, folds, forces, provenance = course.sources(
            t, base, base / "jade", [method]
        )
        parts = []
        parents = []
        for name in pools:
            h, rows = validate_store(base / name, t)
            f, values = training.checked_table(base / (name + "-x"), t, h, rows)
            if (
                h["fitted"]
                or f["features"] != observables.names()
                or f["machine"]["source"] != search_sources()
            ):
                raise ValueError("Changed search")
            parts.append([(name, r, x) for r, x in zip(rows, values, strict=True)])
            parents.append(dict(name=name, pool=digest(h), features=digest(f)))
        jobs = []
        for key, rows in zip(t.ids, zip(*parts, strict=True), strict=True):
            k = folds[key]
            beta = np.asarray(fits[method]["folds"][str(k)]["coefficients"])
            jobs.append((kit, base, out, rows, k, beta, forces[k]))
        rows = run_jobs(jobs, process, out, workers)
        if t.ids != [r["id"] for r in rows]:
            raise ValueError("Incomplete checks")
        write(
            out / "manifest.json",
            dict(
                **provenance,
                lineage=parents,
                names=NAMES,
                source=sha(__file__),
                inference=sha(ford.__file__),
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "base", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("pools", nargs="+")
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
