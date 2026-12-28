"""Fit the same compact scores to local contact fidelity and to global pose error."""

from pathlib import Path
import argparse
import numpy as np
from research.rapids import current
from research.tributary import training, flint
from research.tributary.kit import Training, load, sha, digest, write
from research.tributary.sample import read_case, read_jobs, run_jobs
from research.quartz import pools
from . import rhythm, cadence, luster

NAMES = ("global", *luster.NAMES, "joint", "dual")


def target(d, local):
    if (
        local.shape != (len(d), len(luster.NAMES))
        or not np.isfinite(local).all()
        or local.min() < 0
        or local.max() > 1
        or not np.isfinite(d).all()
    ):
        raise ValueError("Inconsistent targets")
    values = np.column_stack([training.target(d), local])
    center = values - values.mean(axis=0)
    y = center / np.maximum(0.075, center.std(axis=0))
    mixed = 0.5 * y[:, 0] + 0.5 * y[:, 1:].mean(1)
    dual = 0.6 * y[:, 0] + 0.4 * y[:, 1]
    return np.column_stack((y, mixed, dual))


def train(kit, root, fit):
    with Training(kit) as t:
        rows, meta, _ = rhythm.verified(t, root)
        h, targets = training.checked_table(root / "luster", t, meta, rows)
        if h["source"] != sha(luster.__file__) or h["labels"] != list(luster.NAMES):
            raise ValueError("Different local target definition")
        dist, proof = pools.targets(t, root, ("first", "reach", "folio"))
        tasks = dict(zip(t.ids, zip(rows, targets, strict=True), strict=True))

        def sample(i):
            r, v = tasks[i]
            x = read_case(root / "rhythm", r)["x"].astype("f", copy=False)
            contact = read_case(root / "luster", v)["y"].astype(float)
            d = dist[i]
            y = target(d, contact)
            scale = t.data.rows[i]["weight"] ** 0.5
            # With a partial match, a distant pose can still carry information.
            quality = np.exp(min(0.0, 0.43 * (2.5 - d.min())))
            if len(x) != len(y) or not np.isfinite(x).all():
                raise ValueError("Missing targets")
            return x - x.mean(0), y, np.full(len(x), scale * quality / len(x)), scale

        eq = current.fold_equations(t, sample, cadence.FULL)
        models = {}
        for k, (yes, no) in enumerate(t.folds, 1):
            g, b = eq[k]
            for family, width in (("base", cadence.BASE), ("chime", cadence.FULL)):
                for j, name in enumerate(NAMES):
                    v = flint.solve_score((g[:width, :width], b[:width, j]), 0.01)
                    if len(v) + 306 > 999 or not np.isfinite(v).all():
                        raise ValueError("Wrong energy")
                    field = models.setdefault(
                        family + "-" + name, dict(parameters=width + 306, folds={})
                    )
                    field["folds"][str(k)] = dict(
                        fit=digest(yes), check=digest(no), coefficients=v.tolist()
                    )
        write(
            fit,
            dict(
                data=t.provenance(),
                inputs=digest(meta),
                targets=digest(h),
                distances=proof,
                models=models,
                source=sha(__file__),
                application=sha(cadence.__file__),
            ),
        )
        print("Fitted", len(models), "energies", flush=True)


def predict(kit, root, fit, out, workers):
    with Training(kit) as t:
        rows, meta, jobs = rhythm.verified(t, root)
        prev = load(root / "dovetail/manifest.json")
        old = read_jobs(root / "dovetail")
        r = load(fit)
        if (
            prev["jobs_sha256"] != digest(old)
            or [j["id"] for j in old] != t.ids
            or r["inputs"] != digest(meta)
            or r["source"] != sha(__file__)
            or r["application"] != sha(cadence.__file__)
            or r["data"] != t.provenance()
            or r["targets"] != digest(load(root / "luster/manifest.json"))
        ):
            raise ValueError("Wrong prediction ancestry")
        by_fold = {}
        for k, (a, b) in enumerate(t.folds, 1):
            model = {}
            for name, spec in r["models"].items():
                w = spec["folds"][str(k)]
                v = np.asarray(w["coefficients"])
                if (
                    w["fit"] != digest(a)
                    or w["check"] != digest(b)
                    or v.shape not in ((609,), (689,))
                    or not np.isfinite(v).all()
                    or len(v) + 306 != spec["parameters"]
                ):
                    raise ValueError("Wrong model")
                model[name] = v
            by_fold[k] = model
        tasks = []
        for row, d, ref in zip(rows, jobs, old, strict=True):
            inputs = (row, d[4]["shell-tight"], d[0].force)
            tasks.append(
                (
                    kit,
                    root,
                    inputs,
                    by_fold[row["fold"]],
                    ref,
                    prev["names"].index("strong"),
                    out,
                )
            )
        out.mkdir(exist_ok=False)
        logs = run_jobs(tasks, cadence.place, out, workers)
        if [v["id"] for v in logs] != t.ids:
            raise ValueError("Missing choices")
        counts = {"strong": 915, **{k: len(v) + 306 for k, v in by_fold[1].items()}}
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                fit=digest(r),
                control=digest(prev),
                names=list(counts),
                parameters=counts,
                jobs_sha256=digest(logs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "fit"):
        p.add_argument(k, type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.place:
        predict(a.kit, a.root, a.fit, a.place, a.workers)
    else:
        train(a.kit, a.root, a.fit)
