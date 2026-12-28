"""Compare atom and pose scores on identical out-of-fold prediction tasks."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from docking.rapids import brim, cairn
from research.tributary import flint, training
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_case, read_jobs, numeric_save, run_jobs
from . import current

TRIALS = (
    "control",
    "reduced",
    "fields",
    "peaks",
    "preferences",
    "profile",
    "types",
    "cluster",
    "anchors",
)


def prepare(job):
    source, dest, row = job
    measurements = read_case(source, row)
    a = cairn.aggregate(measurements["x"], measurements["types"])
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite feature")
    name = row["id"]
    fingerprint = numeric_save(dest / (name + ".npz"), extra=a)
    return dict(id=name, sha256=fingerprint, pool_sha256=row["pool_sha256"], n=len(a))


def cache(kit, root, dest, workers=4):
    from . import grotto

    with Training(kit) as t:
        raw = root.with_name(root.name + "-grotto")
        pool = load(root / "manifest.json")
        feature, rows = training.checked_table(raw, t, pool, read_jobs(root))
        if feature["native"] != grotto.native() or feature["source"] != sha(
            grotto.__file__
        ):
            raise ValueError("Changed atom features")
        dest.mkdir(exist_ok=False)
        jobs = [(raw, dest, row) for row in rows]
        records = run_jobs(jobs, prepare, dest, workers)
        write(
            dest / "manifest.json",
            dict(
                data=t.provenance(),
                pool=digest(pool),
                features=digest(feature),
                source=sha(cairn.__file__),
                jobs_sha256=digest(records),
            ),
        )


def load_extra(t, root, folder):
    pool = load(root / "manifest.json")
    meta, rows = training.checked_table(folder, t, pool, read_jobs(root))
    if meta["source"] != sha(cairn.__file__):
        raise ValueError("Changed aggregation")
    return {r["id"]: read_case(folder, r)["extra"] for r in rows}, digest(meta)


def train(kit, root, out, settings=TRIALS):
    out.mkdir(exist_ok=False)
    start = monotonic()
    with Training(kit) as t:
        ds = training.Dataset(t, root)
        target, proof = current.registered(t, root)
        extra, extra_id = load_extra(t, root, root.with_name(root.name + "-cairn"))
        record = {}
        for trial in settings:
            base = {
                i: cairn.transform(c.x, extra[i], trial) for i, c in ds.cases.items()
            }
            for mode in ("raw", "rarity"):
                tag = trial + "-" + mode

                def design(i):
                    return brim.relative(base[i], mode)

                def observations(i):
                    return current.preference(ds.cases[i], design(i), target[i])

                width = design(t.ids[0]).shape[1]
                if width > 693:
                    raise ValueError("Budget exceeded")
                eq = current.fold_equations(t, observations, width)
                ridges = (0.01, 0.03, 0.1)
                coef = {
                    k: np.concatenate([flint.solve_score(g, v) for v in ridges], axis=1)
                    for k, g in eq.items()
                }
                results = current.assess(t, design, target, coef)
                for j, value in enumerate(results):
                    name = (
                        f"{tag}-{ridges[j // 4]}-"
                        + ["mixed", "registered", "smooth", "broad"][j % 4]
                    )
                    record[name] = dict(metrics=value, count=width)
                print(
                    tag,
                    width,
                    [round(x["cross"]["2"]["group"] * 100, 2) for x in results],
                    f"{monotonic() - start:.1f}s",
                    flush=True,
                )
                write(
                    out / (tag + ".json"),
                    dict(
                        scores=results,
                        weights=digest({k: v.tolist() for k, v in coef.items()}),
                    ),
                )
            base.clear()
        write(
            out / "manifest.json",
            dict(
                **ds.provenance,
                targets=proof,
                source=sha(__file__),
                extra=extra_id,
                column_code=sha(cairn.__file__),
                fit_code=sha(current.__file__),
                normalization=sha(brim.__file__),
                trials=record,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--trials", nargs="+", default=TRIALS, choices=TRIALS)
    a = p.parse_args()
    folder = a.root.with_name(a.root.name + "-cairn")
    if not folder.exists():
        cache(a.kit, a.root, folder, a.workers)
    train(a.kit, a.root, a.out, a.trials)
