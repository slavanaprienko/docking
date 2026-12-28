"""Check inference equivalence of two full fits on training inputs without scoring labels."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from docking.tributary import chemistry, eddy, forest, observables, output
from docking.tributary.engine import Engine
from .kit import Training, digest, load, write
from .sample import packet, read_case, run_jobs, validate_store


@lru_cache(maxsize=1)
def candidates(left, right):
    return [Engine("canopy", p) for p in (left, right)]


def evaluate(job):
    kit, samples, row, left, right = job
    data = packet(kit)
    system = chemistry.prepare(*data.inputs(row["id"]))
    pool = read_case(samples, row)
    x, d = observables.measure(system.native(), pool)
    z = observables.tree_features(x, d)
    field = eddy.Field(system)
    models = candidates(left, right)
    linear = [x @ model.linear for model in models]
    scores = [
        forest.blend(s, m.trees.predict(z), m.config["fraction"])
        for m, s in zip(models, linear, strict=True)
    ]
    metrics = {}
    for name, ranking in (("flint", linear), ("canopy", scores)):
        idx = [int(r.argmax()) for r in ranking]
        coords = [
            field.step(pool["xyz"][k], model.correction, model.config["scale"])
            for k, model in zip(idx, models, strict=True)
        ]
        # Exclude score metadata. Compare every printed atom, bond and stereo record.
        records = [output.as_sdf(system.mol, p, engine=name) for p in coords]
        metrics[name] = dict(
            winner=idx[0] == idx[1],
            written=records[0] == records[1],
            score_delta=float(np.max(np.abs(ranking[0] - ranking[1]))),
            coordinate_delta=float(np.max(np.abs(coords[0] - coords[1]))),
        )
    return dict(id=row["id"], conditions=metrics)


def main(kit, samples, left, right, out, workers):
    with Training(kit) as data:
        pool, rows = validate_store(samples, data)
        for source in (left, right):
            r = load(source / "recipe.json")
            if (
                r["provenance"]["fit_ids"] != digest(data.ids)
                or r["provenance"]["suite"] != data.suite
                or r["search"] != pool["settings"]
                or r["profiles"]["flint"] != {"updates": 1, "scale": 1.0}
                or r["profiles"]["canopy"]
                != {"updates": 1, "scale": 1.0, "fraction": 0.5}
            ):
                raise ValueError("Expected two full fits on the same registered search")
        out.mkdir(parents=True, exist_ok=False)
        results = run_jobs(
            [(kit, samples, r, left, right) for r in rows], evaluate, out, workers
        )
        if [r["id"] for r in results] != data.ids:
            raise ValueError("Incomplete replication check")
        summary = {}
        for name in ("flint", "canopy"):
            checks = [r["conditions"][name] for r in results]
            summary[name] = dict(
                same_selection=sum(c["winner"] for c in checks),
                same_record=sum(c["written"] for c in checks),
                max_abs_score=max(c["score_delta"] for c in checks),
                max_abs_coordinate=max(c["coordinate_delta"] for c in checks),
            )
        write(
            out / "manifest.json",
            dict(
                role="train",
                pool=digest(pool),
                cases=len(rows),
                candidates=[m.candidate for m in candidates(left, right)],
                summary=summary,
                jobs_sha256=digest(results),
            ),
        )
        print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("kit", "samples", "left", "right", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=4)
    main(**vars(p.parse_args()))
