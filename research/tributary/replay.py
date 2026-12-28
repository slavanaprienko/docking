"""Check out-of-fold inference with the deployment code, without refitting on check data."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from docking.tributary import chemistry
from docking.tributary.engine import Engine
from .kit import Training, digest, load, sha, write
from .labels import distances, summary
from .package import make_package
from .sample import packet, read_case, run_jobs, validate_store


@lru_cache(maxsize=5)
def loaders(directory):
    return Engine("flint", directory), Engine("canopy", directory)


def predict(job):
    kit, samples, out, row, fold = job
    data = packet(kit)
    s = chemistry.prepare(*data.inputs(row["id"]))
    native = s.native()
    pool = read_case(samples, row)
    # Use the frozen search cache, with no targets passed to the ranker.
    a, b = loaders(out / "models" / str(fold))
    pair = b.rank(native, pool, 1)
    i = int(np.argmax(pair[2] @ a.linear))
    j = pair[0][0]
    raw_a = pool["xyz"][i]
    raw_b = pool["xyz"][j]
    final_a = a.adjust(s, raw_a)
    final_b = b.adjust(s, raw_b)
    # Write the selected coordinates for the development-only physical checker.
    from docking.tributary.output import as_sdf

    emitted = {}
    for name, xyz in (("flint", final_a), ("canopy", final_b)):
        p = out / name / (row["id"] + ".sdf")
        with p.open("x") as f:
            f.write(as_sdf(s.mol, xyz, engine=name))
        emitted[name] = sha(p)
    y = data.targets.example(data.data, row["id"])
    pred = np.array([pool["xyz"][0], raw_a, raw_b, final_a, final_b])
    rmsd = distances(s.mol, pred, y.coordinates)
    return dict(
        id=row["id"],
        fold=fold,
        selected=[i, j],
        sdf=emitted,
        rmsd=dict(
            zip(
                ("rill", "flint_raw", "canopy_raw", "flint", "canopy"),
                rmsd.tolist(),
                strict=True,
            )
        ),
    )


def build(data, samples, trees, forces, output, fraction):
    meta, rows = validate_store(samples, data)
    scores = load(trees / "manifest.json")
    corrections = load(forces / "manifest.json")
    weights = load(forces / "weights.json")
    choices = load(trees / "selection.json")
    if (
        digest(weights) != corrections["weights"]
        or digest(choices) != scores["selection"]
        or any(
            r["pool"] != digest(meta) or r["data"] != data.provenance()
            for r in (scores, corrections)
        )
    ):
        raise ValueError("Cannot mix training pools or unverified folds")
    output.mkdir(parents=True, exist_ok=False)
    foldmap = {}
    recipes = []
    for j, (fit, check) in enumerate(data.folds, 1):
        leaf = load(trees / f"fold{j}.json")
        if leaf["fit_ids"] != digest(fit) or leaf["check_ids"] != digest(check):
            raise ValueError("Mismatched fold")
        protocol = dict(role="train", fit_ids=digest(fit), fold=j, suite=data.suite)
        key = make_package(
            output / "models" / str(j),
            meta["settings"],
            protocol,
            leaf["linear"],
            leaf["forest"],
            weights[str(j)]["0.02"],
            fraction=fraction,
        )
        recipes.append(key)
        foldmap.update({i: j for i in check})
    for name in ("flint", "canopy"):
        (output / name).mkdir()
    return rows, meta, recipes, foldmap, choices


def main(kit, samples, trees, forces, output, workers, fraction):
    with Training(kit) as data:
        rows, meta, recipes, foldmap, choices = build(
            data, samples, trees, forces, output, fraction
        )
        jobs = [(kit, samples, output, row, foldmap[row["id"]]) for row in rows]
        results = run_jobs(jobs, predict, output, workers)
        if [r["id"] for r in results] != data.ids:
            raise ValueError("Wrong output roster")
        method = f"canopy_256_{fraction:g}"
        mismatch = sum(r["selected"][1] != choices[method][r["id"]] for r in results)
        if mismatch:
            raise ValueError(f"Canopy changed {mismatch} selections in deployment")
        metrics = {
            name: summary(data, data.ids, [r["rmsd"][name] for r in results])
            for name in results[0]["rmsd"]
        }
        write(
            output / "manifest.json",
            dict(
                data=data.provenance(),
                pool=digest(meta),
                source=sha(__file__),
                recipes=recipes,
                jobs_sha256=digest(results),
                metrics=metrics,
            ),
        )
        for k, r in metrics.items():
            print(
                k,
                [
                    (round(j["2"]["group"], 4), j["2"]["hits"], j["1"]["hits"])
                    for j in r.values()
                ],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "trees", "forces", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--fraction", type=float, choices=(0.25, 0.5, 0.75, 1.0), default=0.5
    )
    main(**vars(p.parse_args()))
