"""Is explicit intramolecular strain informative beyond the surface score?"""

import argparse
from pathlib import Path
import numpy as np
from docking.keystone import fret
from docking.tributary import chemistry, eddy
from docking.rapids import sluice
from research.rapids import channel, current, course
from research.tributary.kit import Training, load, sha, digest, write
from research.tributary import training, flint
from research.tributary.sample import read_case, read_jobs, run_jobs, packet
from . import anchor, atlas, spindle, motif, views


def paths():
    base = list(range(609))
    return {
        "base": base,
        "dihedral": base + list(range(609, 629)),
        "pairs": base + list(range(629, 659)),
        "strain": list(range(659)),
        "excess": base + [609 + i for i in range(50) if i % 5 >= 3],
    }


def inputs(t, root):
    rows, meta = atlas.verified(t, root, root / "atlas")
    m, ext = training.checked_table(root / "spindle", t, meta, rows)
    if (
        m["source"] != sha(spindle.__file__)
        or m["strain"] != sha(fret.__file__)
        or m["names"] != fret.NAMES
    ):
        raise ValueError("Changed intramolecular terms")
    return (
        list(zip(rows, ext, strict=True)),
        meta,
        dict(poses=digest(meta), strain=digest(m)),
    )


def read(root, record):
    row, extra = record
    data = read_case(root / "atlas", row)
    x = read_case(root / "spindle", extra)["x"]
    if (
        data["x"].shape != (row["poses"], 609)
        or x.shape != (row["poses"], 50)
        or not np.isfinite(x).all()
        or not np.isfinite(data["x"]).all()
    ):
        raise ValueError("Wrong terms")
    return data["xyz"], np.column_stack((data["x"], x))


def train(kit, root, fit):
    with Training(kit) as t:
        items, meta, trace = inputs(t, root)
        targets, values = training.checked_table(
            root / "atlas/channel", t, meta, [r for r, _ in items]
        )
        if targets["key"] != "xyz" or targets["source"] != sha(channel.__file__):
            raise ValueError("Wrong labels")
        records = dict(zip(t.ids, zip(items, values, strict=True), strict=True))

        def observation(i):
            r, v = records[i]
            _, x = read(root, r)
            d = np.asarray(v["rmsd"])
            if len(x) != len(d) or not np.isfinite(d).all():
                raise ValueError("Incomplete labels")
            y = np.column_stack((training.target(d), np.exp(-0.5 * (d / 1.5) ** 2)))
            y -= y.mean(0)
            y /= np.maximum(0.075, y.std(0))
            w = t.data.rows[i]["weight"] ** 0.5
            q = np.exp(min(0.0, 0.86 * (2.5 - d.min())))
            x = x.astype("f", copy=False)
            return x - x.mean(0), y, np.full(len(x), w * q / len(x)), w

        eq = current.fold_equations(t, observation, 659)
        fits = {}
        for k, (allowed, held) in enumerate(t.folds, 1):
            g, h = eq[k]
            for mode, cols in paths().items():
                for r, m in ((0.01, 0), (0.03, 0), (0.01, 1)):
                    beta = flint.solve_score((g, h[:, m]), r, cols)[cols]
                    if len(beta) + 306 > 999 or not np.isfinite(beta).all():
                        raise ValueError("Invalid energy score")
                    model = fits.setdefault(
                        f"{mode}-{r:g}-{m}",
                        dict(columns=cols, regularizer=r, target=m, folds={}),
                    )
                    model["folds"][str(k)] = dict(
                        fit=digest(allowed), check=digest(held), score=beta.tolist()
                    )
        write(
            fit,
            dict(
                data=t.provenance(),
                inputs=trace,
                targets=digest(targets),
                models=fits,
                source=sha(__file__),
            ),
        )
        print("Fitted", len(fits), "five-search energies", flush=True)


def place(job):
    kit, root, item, prior, at, fold, base, models, out = job
    key = item[0]["id"]
    s = chemistry.prepare(*packet(kit).inputs(key))
    f, g = eddy.Field(s), sluice.Clearance(s)
    xyz, x = read(root, item)
    rank, force = base
    old = views.focus(
        s, xyz, np.ascontiguousarray(x[:, :609]) @ rank, f, g, force, "density"
    )
    anchor.verify(old, read_case(root / "motif", prior)["xyz"][at])
    all_xyz = [old]
    for b in models.values():
        all_xyz.append(views.focus(s, xyz, x @ b, f, g, force, "density"))
    return course.save(g, out, key, fold, np.stack(all_xyz))


def evaluate(kit, root, fit, out, workers):
    with Training(kit) as t:
        rows, _, proof = inputs(t, root)
        run = load(fit)
        ref = load(root / "motif/manifest.json")
        old = read_jobs(root / "motif")
        models, baseline = motif.folds(t, root / "fits")
        if (
            run["source"] != sha(__file__)
            or run["data"] != t.provenance()
            or run["inputs"] != proof
            or ref["terms"] != baseline
            or ref["source"] != sha(motif.__file__)
            or ref["jobs_sha256"] != digest(old)
            or [v["id"] for v in old] != t.ids
        ):
            raise ValueError("Unmatched reference")
        labels = {"surface-all": 915}
        fitted = {}
        for k, (train, held) in enumerate(t.folds, 1):
            fitted[k] = {}
            for name, field in run["models"].items():
                x = field["folds"][str(k)]
                cols = field["columns"]
                v = np.asarray(x["score"])
                if (
                    x["fit"] != digest(train)
                    or x["check"] != digest(held)
                    or cols != paths()[name.split("-")[0]]
                    or v.shape != (len(cols),)
                    or not np.isfinite(v).all()
                ):
                    raise ValueError("Changed fold")
                b = np.zeros(659)
                b[cols] = v
                fitted[k][name] = b
                labels[name] = 306 + len(cols)
        pos = ref["names"].index("surface-all")
        tasks = []
        for item, prior in zip(rows, old, strict=True):
            k = prior["fold"]
            core = (models[k][0]["shell-tight"], models[k][1])
            tasks.append((kit, root, item, prior, pos, k, core, fitted[k], out))
        out.mkdir(exist_ok=False)
        logs = run_jobs(tasks, place, out, workers)
        if [r["id"] for r in logs] != t.ids:
            raise ValueError("Missing selections")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                fit=digest(run),
                control=digest(ref),
                names=list(labels),
                parameters=labels,
                jobs_sha256=digest(logs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "fit"):
        p.add_argument(k, type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.place:
        evaluate(a.kit, a.root, a.fit, a.place, a.workers)
    else:
        train(a.kit, a.root, a.fit)
