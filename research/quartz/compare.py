"""Measure selection changes on the same two searches with the same final motion."""

import argparse
from pathlib import Path
import numpy as np

from docking.rapids import jade, sluice
from research.rapids import course
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_jobs, run_jobs
from . import lode, pools


def read_fits(t, root, path, evidence):
    manifest = load(path / "manifest.json")
    if (
        manifest["scope"] != "folds"
        or len(manifest["hashes"]) != 5
        or manifest["source"] != sha(lode.__file__)
    ):
        raise ValueError("Expected fold fits")
    fits = {}
    for k, (fit, check) in enumerate(t.folds, 1):
        r = load(path / f"fold-{k}.json")
        if (
            digest(r) != manifest["hashes"][k - 1]
            or r["fold"] != k
            or r["data"] != t.provenance()
            or r["fit"] != digest(fit)
            or r["check"] != digest(check)
            or r["source"] != manifest["source"]
            or r["ridge"] != manifest["ridge"]
            or r["pool"] != evidence["pools"]["reach"]["search"]
            or r["features"] != evidence["pools"]["reach"]["features"]
            or r["labels"] != digest(load(root / "reach-channel/manifest.json"))
        ):
            raise ValueError("Wrong training set or model")
        fits[k] = {
            name: np.array(s["coefficients"], float) for name, s in r["models"].items()
        }
        if set(fits[k]) != {"soft", "lode"} or any(
            v.shape != (373,) or not np.isfinite(v).all() for v in fits[k].values()
        ):
            raise ValueError("Unexpected energy weights")
    return fits, digest(manifest)


def predict(item):
    r, weights, out = item
    system, coords, x = pools.inputs(r)
    from docking.rapids import ford, wick
    from docking.tributary import eddy

    field = eddy.Field(system)
    guard = sluice.Clearance(system)
    all_coords = []
    for beta in (r.rank, weights["soft"], weights["lode"]):
        modes = ford.Modes.select(system, coords, x @ beta)
        _, _, mean = jade.choose(system, modes, "local")
        final = wick.ease(
            system, guard.retract(field.step(mean, r.force, 1.0), 0.80), guard
        )
        all_coords.extend([modes.points[0], final])
    return course.save(guard, out, r.key, r.fold, np.stack(all_coords))


def run(kit, root, folder, out, workers):
    with Training(kit) as t:
        requests, meta = pools.roster(t, root)
        models, stamp = read_fits(t, root, folder, meta)
        out.mkdir(exist_ok=False)
        rows = run_jobs(
            [(r, models[r.fold], out) for r in requests], predict, out, workers
        )
        if [j["id"] for j in rows] != t.ids:
            raise ValueError("Incomplete run")
        names = [n + s for n in ("jade", "soft", "lode") for s in (".highest", "")]
        write(
            out / "manifest.json",
            dict(
                **meta,
                source=sha(__file__),
                model=stamp,
                names=names,
                jobs_sha256=digest(rows),
            ),
        )


def screen(kit, folder):
    from research.tributary.labels import summary

    with Training(kit) as t:
        meta = load(folder / "manifest.json")
        rows = read_jobs(folder)
        folds = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
        if (
            meta["data"] != t.provenance()
            or digest(rows) != meta["jobs_sha256"]
            or [(r["id"], r["fold"]) for r in rows] != [(i, folds[i]) for i in t.ids]
        ):
            raise ValueError("Wrong pose set")
        from research.tributary.training import checked_table
        from research.rapids import channel

        m, values = checked_table(folder / "channel", t, meta, rows)
        if m["source"] != sha(channel.__file__):
            raise ValueError("Unknown distance function")
        dist = np.array([v["rmsd"] for v in values])
        steric = np.array([v["steric"] for v in rows], bool)
        if (
            dist.shape != steric.shape
            or dist.shape != (len(t.ids), len(meta["names"]))
            or not np.isfinite(dist).all()
        ):
            raise ValueError("Incomplete distance screen")
        data = {}
        for k, n in enumerate(meta["names"]):
            data[n] = {}
            for label, d in (
                ("geometry", dist[:, k]),
                ("steric", np.where(steric[:, k], dist[:, k], 1e3)),
            ):
                tab = summary(t, t.ids, d)
                data[n][label] = tab
                c, r = tab["cross"], tab["redock"]
                print(
                    f"{n:22s} {label:8s}  {c['2']['group']:.2%}  {c['2']['hits']:4d}  {c['1']['hits']:4d}   {r['2']['group']:.2%} {r['2']['hits']:3d}"
                )
        write(
            folder / "screen.json",
            dict(
                metrics=data, input=digest(meta), labels=digest(m), source=sha(__file__)
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--report", action="store_true")
    a = parser.parse_args()
    if a.report:
        screen(a.kit, a.out)
    elif a.root and a.folder:
        run(a.kit, a.root, a.folder, a.out, a.workers)
    else:
        parser.error("Specify --root and --folder for inference")
