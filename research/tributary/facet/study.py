"""Compare union-of-caps surface areas on the original, frozen candidate pool."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import monotonic

import numpy as np

from docking.tributary import chemistry, eddy, observables
from .. import flint
from ..kit import Training, digest, sha, write
from ..sample import numeric_save, packet, read_case, run_jobs, validate_store
from ..training import Dataset, record, aggregate, display
from . import _facet


def names():
    return [
        f"surface.{key}.{kind}"
        for key in eddy.ATOM_NAMES
        for kind in ("overlap", "touch", "desolvation", "polar", "nonpolar", "exposed")
    ]


def extract(job):
    kit, root, out, row = job
    t = packet(kit)
    s = chemistry.prepare(*t.inputs(row["id"]))
    poses = read_case(root, row)
    x = _facet.measure(s.box, s.protein, s.ligand, poses["xyz"]).astype("f")
    if x.shape != (row["poses"], len(names())) or not np.isfinite(x).all():
        raise ValueError("Invalid surface calculation")
    fp = numeric_save(out / (row["id"] + ".npz"), surface=x)
    return dict(id=row["id"], sha256=fp, pool_sha256=row["sha256"])


def main(kit, samples, output, workers):
    with Training(kit) as t:
        meta, rows = validate_store(samples, t)
        output.mkdir(parents=True, exist_ok=False)
        extra = run_jobs(
            [(kit, samples, output, r) for r in rows], extract, output, workers
        )
        ds = Dataset(t, samples)
        base = len(observables.names())
        for r, s in zip(rows, extra, strict=True):
            if r["id"] != s["id"] or r["sha256"] != s["pool_sha256"]:
                raise ValueError("Mismatched surface observations")
            c = ds.cases[r["id"]]
            q = read_case(output, s)["surface"]
            ds.cases[c.key] = replace(c, x=np.column_stack([c.x, q]))
        predictions = {}
        for j in range(1, 6):
            start = monotonic()
            fit, check = ds.split(j)
            eq = flint.equations(fit, 0.5)
            settings = {}
            for group in ("core", "nores"):
                for r in (0.01, 0.03, 0.10):
                    idx = flint.design(group) + list(range(base, base + len(names())))
                    label = f"facet_{group}_{r:g}"
                    beta = flint.solve_score(eq, r, idx)
                    settings[label] = beta.tolist()
                    for c in check:
                        record(predictions, c, [(label, c.x @ beta)])
            write(
                output / f"fold{j}.json",
                dict(
                    fit_ids=digest([c.key for c in fit]),
                    check_ids=digest([c.key for c in check]),
                    coefs=settings,
                ),
            )
            print(f"Fold {j} in {monotonic() - start:.1f}s", flush=True)
        metrics = aggregate(ds, predictions)
        display(metrics)
        write(output / "selection.json", predictions)
        write(output / "metrics.json", metrics)
        write(
            output / "manifest.json",
            dict(
                **ds.provenance,
                source=sha(__file__),
                code=sha(Path(__file__).with_name("patch.cpp")),
                equations=sha(flint.__file__),
                selection=digest(predictions),
                metrics=digest(metrics),
                measurements=digest(extra),
                channels=names(),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=1)
    main(**vars(p.parse_args()))
