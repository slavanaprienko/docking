"""Out-of-fold comparison of rigid and torsional clash resolution, on training data only."""

import argparse
from pathlib import Path

import numpy as np

from docking.tributary import eddy, chemistry
from docking.rapids import sluice
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import (
    validate_store,
    read_case,
    run_jobs,
    packet,
    numeric_save,
)
from research.tributary.audit import FLINT, verify_fit
from research.tributary.training import checked_table
from research.tributary.labels import summary

NAMES = (
    "linear",
    "eddy",
    "plain80",
    "half80",
    "step77",
    "step80",
    "step84",
    "step90",
    "two80",
)


def shifts(job):
    kit, pool, folder, row, fold, ix, beta = job
    tr = packet(kit)
    case = row["id"]
    system = chemistry.prepare(*tr.inputs(case))
    steric = sluice.Clearance(system)
    field = eddy.Field(system)
    x = read_case(pool, row)["xyz"][ix]
    y = field.step(x, beta, 1.0)
    z = steric.retract(y, 0.80)
    xyz = np.stack(
        [
            x,
            y,
            steric.retract(x, 0.80),
            steric.retract(field.step(x, beta, 0.5), 0.80),
            steric.retract(y, 0.77),
            z,
            steric.retract(y, 0.84),
            steric.retract(y, 0.90),
            steric.retract(field.step(z, beta, 1.0), 0.80),
        ]
    )
    flags = [bool(steric.gap(p) >= 0.75) for p in xyz]
    fingerprint = numeric_save(folder / (case + ".npz"), xyz=xyz)
    return dict(
        id=case, fold=fold, poses=len(xyz), sha256=fingerprint, idx=ix, steric=flags
    )


def load_shifts(t, base):
    meta = load(base / "eddy/manifest.json")
    weights = load(base / "eddy/weights.json")
    linear = load(base / "linear/manifest.json")
    verify_fit(t, base / "linear")
    if (
        meta["pool"] != digest(load(base / "first/manifest.json"))
        or meta["data"] != t.provenance()
        or meta["weights"] != digest(weights)
        or meta["method"] != FLINT
        or meta["selection"] != linear["selection"]
        or meta["source"] != sha(Path(__file__).parents[1] / "tributary/eddy.py")
        or sha(eddy.__file__) != meta["inference"]
    ):
        raise ValueError("Unverified fold weights")
    return {k: np.asarray(weights[str(k)]["0.02"], dtype=float) for k in range(1, 6)}


def main(kit, base, output, workers):
    with Training(kit) as t:
        pool = base / "first"
        meta, entries = validate_store(pool, t)
        linear = load(base / "linear/manifest.json")
        picks = load(base / "linear/selection.json")
        weights = load_shifts(t, base)
        if (
            linear["selection"] != digest(picks)
            or linear["pool"] != digest(meta)
            or set(picks[FLINT]) != set(t.ids)
        ):
            raise ValueError("Incorrect selections")
        folds = {case: k for k, (_, check) in enumerate(t.folds, 1) for case in check}
        tasks = [
            (kit, pool, output, e, folds[i], picks[FLINT][i], weights[folds[i]])
            for i, e in zip(t.ids, entries, strict=True)
        ]
        output.mkdir(exist_ok=False)
        rows = run_jobs(tasks, shifts, output, workers)
        write(
            output / "manifest.json",
            dict(
                pool=digest(meta),
                data=t.provenance(),
                jobs_sha256=digest(rows),
                linear=digest(linear),
                method=FLINT,
                eddy=digest(load(base / "eddy/manifest.json")),
                names=NAMES,
                source=sha(__file__),
                clearance=sha(sluice.__file__),
            ),
        )


def report(kit, output):
    from research.tributary.physical import read_records

    with Training(kit) as t:
        meta = load(output / "manifest.json")
        entries = read_records(output)
        if (
            meta["data"] != t.provenance()
            or meta["jobs_sha256"] != digest(entries)
            or [r["id"] for r in entries] != t.ids
        ):
            raise ValueError("Unknown training archive")
        labels, rows = checked_table(output / "channel", t, meta, entries)
        out = {}
        for i, n in enumerate(meta["names"]):
            values = np.asarray([r["rmsd"][i] for r in rows])
            clear = np.asarray([r["steric"][i] for r in entries])
            geo = summary(t, t.ids, values)
            success = summary(t, t.ids, np.where(clear, values, 1e4))
            out[n] = dict(
                geometry=geo, steric_screen=success, overlap=int((~clear).sum())
            )
            print(
                n,
                geo["cross"]["2"]["hits"],
                out[n]["overlap"],
                [
                    (round(r["2"]["group"], 4), r["2"]["hits"], r["1"]["hits"])
                    for r in success.values()
                ],
            )
        write(
            output / "diagnosis.json",
            dict(methods=out, targets=digest(labels), archive=digest(meta)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "base", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--report", action="store_true")
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    if a.report:
        report(a.kit, a.output)
    else:
        main(a.kit, a.base, a.output, a.workers)
