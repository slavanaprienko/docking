"""Check the deployed calculation against recorded purged predictions on training.

Recompute the choice and final molecular record for every cached search.
For a deterministic subset of inputs also rerun every native search from scratch.
"""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from docking.rapids import jade, ford, wick
from docking.tributary import chemistry, observables, output
from research.tributary import training
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_case, run_jobs, packet, validate_store
from research.tributary.audit import roster, require
from . import course, ford as study


def trial(job):
    kit, base, dest, entry, k, index, policy, rerun, parts, score, force, use_h = job
    name = entry["id"]
    if entry["fold"] != k:
        raise ValueError("Prediction mismatch")
    system = chemistry.prepare(*packet(kit).inputs(name))
    pocket = system.native()
    coords = []
    features = []
    for sub, h, other, settings in parts:
        require(name == h["id"] == other["id"], name)
        pool = read_case(base / sub, h)
        x = read_case(base / (sub + "-x"), other)["x"]
        if rerun:
            replay = pocket.search(**settings)
            for field in pool:
                np.testing.assert_array_equal(pool[field], replay[field])
            raw, _ = observables.measure(pocket, replay)
            np.testing.assert_array_equal(raw, x)
        coords.append(pool["xyz"])
        features.append(x)
    expected = read_case(dest, entry)["xyz"][index]
    actual, _ = jade.decide(
        system,
        np.concatenate(coords),
        np.concatenate(features),
        score,
        force,
        policy,
        hydrogens=use_h,
    )
    old = output.as_sdf(system.mol, expected, engine="jade")
    new = output.as_sdf(system.mol, actual, engine="jade")
    if new != old or not np.array_equal(actual, expected):
        raise RuntimeError("Prediction differs from the recorded variant")
    return dict(id=name, fold=k, replayed=rerun, pose=digest(new))


def run(kit, base, folder, candidate, policy, out, workers, stride, hydrogen_dir=None):
    start = monotonic()
    with Training(kit) as t:
        rec = load(candidate / "manifest.json")
        require(
            rec["inference"] == sha(ford.__file__)
            and rec["source"] == sha(study.__file__),
            "different decision rule",
        )
        rows = roster(t, candidate, rec)
        models, _, folds, weights, details = course.sources(
            t, base, folder, rec["methods"]
        )
        require(
            all(rec[key] == value for key, value in details.items()),
            "different sources",
        )
        require(len(models) == 1, "multiple fits")
        model = next(iter(models.values()))
        require(
            model["setting"][:2] == ["reduced", "raw"], "different feature transform"
        )
        headers = []
        searches = []
        for item in rec["lineage"]:
            name = item["name"]
            src, raw = validate_store(base / name, t)
            feat, other = training.checked_table(base / (name + "-x"), t, src, raw)
            require(
                not src["fitted"]
                and digest(src) == item["pool"]
                and digest(feat) == item["features"],
                "different pool",
            )
            settings = src["settings"]
            headers.append(
                [(name, h, y, settings) for h, y in zip(raw, other, strict=True)]
            )
            searches.append(settings)
        j = rec["names"].index(policy)
        decision = digest(rec)
        prediction_dir = candidate
        if hydrogen_dir is not None:
            post = load(hydrogen_dir / "manifest.json")
            require(
                post["parent"] == digest(rec)
                and post["method"] == policy
                and post["names"] == ["wick"]
                and post["inference"] == sha(wick.__file__)
                and post["data"] == t.provenance(),
                "other hydrogen program",
            )
            j = 0
            decision = digest(post)
            prediction_dir = hydrogen_dir
            rows = roster(t, hydrogen_dir, post)
        jobs = []
        for n, (i, row, parts) in enumerate(
            zip(t.ids, rows, zip(*headers, strict=True), strict=True)
        ):
            k = folds[i]
            coef = np.asarray(model["folds"][str(k)]["coefficients"])
            jobs.append(
                (
                    kit,
                    base,
                    prediction_dir,
                    row,
                    k,
                    j,
                    policy,
                    n % stride == 0,
                    parts,
                    coef,
                    weights[k],
                    hydrogen_dir is not None,
                )
            )
        out.mkdir(exist_ok=False)
        comparisons = run_jobs(jobs, trial, out, workers)
        require([r["id"] for r in comparisons] == t.ids, "incomplete parity")
        total = sum(r["replayed"] for r in comparisons)
        result = dict(
            records=digest(comparisons),
            cases=len(comparisons),
            complete_searches=total,
            policy=policy,
            stride=stride,
            training=t.provenance(),
            candidate=decision,
            hydrogens=hydrogen_dir is not None,
            initial=digest(rec),
            rank_fits=rec["selection"],
            force_fits=rec["eddy"],
            recipe=model["setting"],
            searches=searches,
            method=rec["methods"][0],
            inference=sha(jade.__file__),
            source=sha(__file__),
        )
        write(out / "manifest.json", result)
        print(
            f"Reproduced {len(comparisons)} poses and {total} searches in {monotonic() - start:.1f}s"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "base", "folder", "candidate"):
        p.add_argument(n, type=Path)
    p.add_argument("policy", choices=("local", "strong"))
    p.add_argument("out", type=Path)
    p.add_argument("--hydrogen-dir", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stride", type=int, default=71)
    a = p.parse_args()
    if a.stride < 1:
        p.error("Positive stride required")
    run(**vars(a))
