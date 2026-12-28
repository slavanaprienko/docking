"""Test local atom energies and the effect of whole versus per-atom supervision."""

import argparse
from pathlib import Path

import numpy as np

from docking.keystone import fresco
from docking.rapids import sluice
from docking.tributary import chemistry, eddy
from research.rapids import course, current
from research.tributary import flint
from research.tributary.kit import Training, load, write, sha, digest
from research.tributary.sample import read_case, read_jobs, run_jobs, packet
from . import anchor, motif, tiles, views

SIZES = {"compact": (1, 60), "typed": (6, 104)}
MODES = {
    "linear": ("linear", 0.20),
    "robust": ("robust", 0.20),
    "weak": ("weak", 0.20),
    "strong": ("robust", 0.45),
}


def fit(equations, classes, width):
    if (
        equations.shape != (6, 104, 108)
        or not np.isfinite(equations).all()
        or (classes, width) not in SIZES.values()
    ):
        raise ValueError("Unknown moments")
    if classes == 1:
        equations = equations.sum(axis=0, keepdims=True)
    result = {}
    for j, name in enumerate(tiles.LABELS):
        rows = []
        for g in equations:
            cov = g[:width, :width]
            rhs = g[:width, 104 + j]
            rows.append(flint.solve_score((cov, rhs), 0.04))
        result[name] = np.stack(rows)
    return result


def train(kit, root, path):
    with Training(kit) as t:
        _, items, m = tiles.verified(t, root)
        wanted = current.partition(t)
        cache = {k: np.zeros((6, 104, 108)) for k in range(1, 6)}
        sums = {k: 0.0 for k in cache}
        seen = {k: [] for k in cache}
        for r in items:
            i = r["id"]
            if not wanted[i]:
                continue
            matrix = read_case(root / "tiles", r)["moments"].astype(float)
            if matrix.shape != cache[1].shape or not np.isfinite(matrix).all():
                raise ValueError("Invalid moment bank")
            w = np.sqrt(t.data.rows[i]["weight"])
            for k in wanted[i]:
                seen[k].append(i)
                cache[k] += matrix * w
                sums[k] += w
        specs = {}
        for k, (allowed, checks) in enumerate(t.folds, 1):
            if sorted(seen[k]) != sorted(allowed) or set(seen[k]) & set(checks):
                raise ValueError("Different purged fold")
            for size, (groups, width) in SIZES.items():
                solutions = fit(cache[k] / sums[k], groups, width)
                for label, v in solutions.items():
                    name = size + "-" + label
                    desc = specs.setdefault(
                        name,
                        dict(parameters=915 + v.size, shape=list(v.shape), folds={}),
                    )
                    desc["folds"][str(k)] = dict(
                        fit=digest(allowed), check=digest(checks), value=v.tolist()
                    )
        write(
            path,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                equations=digest(m),
                models=specs,
                penalty=0.04,
            ),
        )
        print("Fitted local potentials", len(specs), flush=True)


def verified(t, root, path):
    r = load(path)
    rows, _, m = tiles.verified(t, root)
    if (
        r["data"] != t.provenance()
        or r["source"] != sha(__file__)
        or r["equations"] != digest(m)
    ):
        raise ValueError("Different local energy")
    models = {}
    for k, (allowed, held) in enumerate(t.folds, 1):
        models[k] = {}
        for label, v in r["models"].items():
            model = v["folds"][str(k)]
            w = np.array(model["value"])
            if (
                model["fit"] != digest(allowed)
                or model["check"] != digest(held)
                or w.shape != SIZES[label.split("-")[0]]
                or not np.isfinite(w).all()
                or w.size + 915 != v["parameters"]
                or v["parameters"] > 2000
            ):
                raise ValueError("Mismatched estimator")
            models[k][label] = w
    return rows, models, digest(r)


def predict(job):
    kit, root, row, prior, at, anchor_fit, models, out = job
    key = row["id"]
    sys = chemistry.prepare(*packet(kit).inputs(key))
    r = read_case(root / "rhythm", row)
    xyz = r["xyz"]
    x, types = fresco.measure(sys, xyz)
    x = fresco.centered(x)
    b, force = anchor_fit
    z = np.ascontiguousarray(r["x"][:, :609]) @ b["shell-tight"]
    f, g = eddy.Field(sys), sluice.Clearance(sys)

    def point(score):
        return views.focus(sys, xyz, score, f, g, force, "density")

    base = point(z)
    anchor.verify(base, read_case(root / "dovetail", prior)["xyz"][at])
    poses = [base]
    for model in models.values():
        atom = fresco.evaluate(x, types, model)
        for policy, w in MODES.values():
            local = fresco.summary(atom, policy)
            poses.append(point(fresco.combine(z, local, w)))
    return course.save(g, out, key, row["fold"], np.stack(poses))


def place(kit, root, fitfile, out, workers):
    with Training(kit) as t:
        rows, models, stamp = verified(t, root, fitfile)
        weights, terms = motif.folds(
            t, root / "anchor", surface=root / "shoal-fit.json"
        )
        header = load(root / "dovetail/manifest.json")
        old = read_jobs(root / "dovetail")
        if (
            header["data"] != t.provenance()
            or header["jobs_sha256"] != digest(old)
            or [(r["id"], r["fold"]) for r in rows]
            != [(r["id"], r["fold"]) for r in old]
        ):
            raise ValueError("Unverified prior")
        idx = header["names"].index("strong")
        tasks = [
            (kit, root, r, v, idx, weights[r["fold"]], models[r["fold"]], out)
            for r, v in zip(rows, old, strict=True)
        ]
        out.mkdir(exist_ok=False)
        jobs = run_jobs(tasks, predict, out, workers)
        counts = {"strong": 915}
        for label, v in models[1].items():
            for name in MODES:
                counts[label + "-" + name] = 915 + v.size
        if [j["id"] for j in jobs] != t.ids or any(
            r["poses"] != len(counts) for r in jobs
        ):
            raise ValueError("Incomplete predictions")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                terms=terms,
                fit=stamp,
                branches=MODES,
                control=digest(header),
                names=list(counts),
                parameters=counts,
                jobs_sha256=digest(jobs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("kit", "root", "fit"):
        p.add_argument(a, type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.place:
        place(a.kit, a.root, a.fit, a.place, a.workers)
    else:
        train(a.kit, a.root, a.fit)
