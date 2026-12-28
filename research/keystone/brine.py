"""Compare receptor and ligand surface contributions in the first-stage energy.

After measuring local solvent-accessible area on the receptor, compare a
ligand-only surface model, receptor-only terms, and joint surfaces with or
without explicit polar response. Score the same three raw candidate pools.
"""

from pathlib import Path
import argparse
import numpy as np

from docking.rapids import sluice
from docking.tributary import chemistry, eddy
from research.rapids import course, current
from research.quartz import pools
from research.tributary import training, flint
from research.tributary.kit import Training, load, digest, sha, write
from research.tributary.sample import packet, read_case, read_jobs, run_jobs
from . import anchor, views, library, rhythm, deltafield


def specs(names):
    if (
        len(names) != 759
        or len(set(names)) != len(names)
        or any(not x.startswith("lagoon.") for x in names[609:])
    ):
        raise ValueError("Noncanonical surface features")
    basic = list(range(373))
    polar = list(range(373, 465))
    surface = list(range(465, 609))
    water = list(range(609, 759))
    compact = [
        i
        for i in water
        if names[i].startswith(("lagoon.patch.", "lagoon.bridge.", "lagoon.shield."))
    ]
    if len(compact) != 66:
        raise ValueError("Wrong water terminology")
    modes = {
        "ligand": basic + polar + surface,
        "protein": basic + polar + water,
        "faces": basic + surface + water,
        "compact": basic + polar + surface + compact,
        "whole": basic + polar + surface + water,
    }
    return {
        name: dict(columns=cols, parameters=len(cols) + 306)
        for name, cols in modes.items()
    }


def inputs(t, root):
    rows, m, desc = rhythm.verified(t, root)
    extra, aligned = training.checked_table(root / "deltafield", t, m, rows)
    if (
        extra["source"] != sha(deltafield.__file__)
        or extra["features"] != library.fingerprint("lagoon")
        or any(r["terms"] != digest(extra["names"]) for r in aligned)
    ):
        raise ValueError("Different surface calculation")
    names = m["names"][:609] + extra["names"]
    return (
        list(zip(rows, aligned, strict=True)),
        desc,
        names,
        dict(features=digest(m), extra=digest(extra)),
    )


def matrix(root, entry):
    r, b = entry
    data = read_case(root / "rhythm", r)
    x = read_case(root / "deltafield", b)["x"]
    v = np.column_stack((data["x"][:, :609], x))
    if v.shape != (r["poses"], 759) or not np.isfinite(v).all():
        raise ValueError("Incorrect design")
    return data["xyz"], v


def train(kit, root, out):
    with Training(kit) as t:
        rows, _, names, proof = inputs(t, root)
        dist, stamp = pools.targets(t, root, ("first", "reach", "folio"))
        rules = specs(names)
        cases = dict(zip(t.ids, rows, strict=True))
        fits = {}
        for use in ("all", "reach"):

            def batch(i):
                r = cases[i][0]
                _, x = matrix(root, cases[i])
                y = dist[i]
                if len(x) != len(y):
                    raise ValueError("Different contacts and labels")
                if use == "reach":
                    start, span, _ = r["counts"]
                    x = x[start : start + span]
                    y = y[start : start + span]
                values = training.target(y)
                centered = values - values.mean()
                target = (centered / max(0.075, centered.std()))[:, None]
                scale = t.data.rows[i]["weight"] ** 0.5
                q = np.exp(min(0.0, 0.86 * (2.5 - y.min())))
                v = x.astype("f", copy=False)
                return v - v.mean(0), target, np.full(len(v), scale * q / len(v)), scale

            eq = current.fold_equations(t, batch, len(names))
            for j, (allowed, check) in enumerate(t.folds, 1):
                g, h = eq[j]
                for name, info in rules.items():
                    cols = info["columns"]
                    for penalty in (0.01, 0.03):
                        v = flint.solve_score((g, h[:, 0]), penalty, cols)[cols]
                        if (
                            len(v) + 306 != info["parameters"]
                            or len(v) > 1694
                            or not np.isfinite(v).all()
                        ):
                            raise ValueError("Bad coefficients")
                        model = fits.setdefault(
                            f"{use}-{name}-{penalty:g}",
                            dict(rule=name, subset=use, ridge=penalty, folds={}),
                        )
                        model["folds"][str(j)] = dict(
                            fit=digest(allowed), check=digest(check), values=v.tolist()
                        )
            print("Fitted", use, flush=True)
        write(
            out,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                application=sha(flint.__file__),
                inputs=proof,
                targets=stamp,
                names=names,
                rules=rules,
                models=fits,
            ),
        )


def predict(job):
    kit, root, pair, rank, force, models, ref, at, out = job
    r = pair[0]
    s = chemistry.prepare(*packet(kit).inputs(r["id"]))
    xyz, x = matrix(root, pair)
    field = eddy.Field(s)
    guard = sluice.Clearance(s)
    old = views.focus(
        s, xyz, np.ascontiguousarray(x[:, :609]) @ rank, field, guard, force, "density"
    )
    anchor.verify(old, read_case(root / "dovetail", ref)["xyz"][at])
    poses = [old]
    for beta in models.values():
        poses.append(views.focus(s, xyz, x @ beta, field, guard, force, "density"))
    return course.save(guard, out, r["id"], r["fold"], np.stack(poses))


def evaluate(kit, root, fit, out, workers):
    with Training(kit) as t:
        rows, desc, names, proof = inputs(t, root)
        m = load(fit)
        if (
            m["data"] != t.provenance()
            or m["rules"] != specs(names)
            or m["names"] != names
            or m["inputs"] != proof
            or m["source"] != sha(__file__)
            or m["application"] != sha(flint.__file__)
        ):
            raise ValueError("Wrong training inputs")
        models = {}
        budget = {"strong": 915}
        for k, (allowed, check) in enumerate(t.folds, 1):
            models[k] = {}
            for key, model in m["models"].items():
                spec = m["rules"][model["rule"]]
                w = model["folds"][str(k)]
                if (
                    w["fit"] != digest(allowed)
                    or w["check"] != digest(check)
                    or len(w["values"]) + 306 != spec["parameters"]
                ):
                    raise ValueError("Unmatched split")
                v = np.zeros(len(names))
                v[spec["columns"]] = w["values"]
                models[k][key] = v
                budget[key] = spec["parameters"]
        old = load(root / "dovetail/manifest.json")
        control = read_jobs(root / "dovetail")
        if old["jobs_sha256"] != digest(control) or [r["id"] for r in control] != t.ids:
            raise ValueError("Unmatched control")
        tasks = [
            (
                kit,
                root,
                pair,
                d[4]["shell-tight"],
                d[0].force,
                models[pair[0]["fold"]],
                c,
                old["names"].index("strong"),
                out,
            )
            for pair, d, c in zip(rows, desc, control, strict=True)
        ]
        out.mkdir(exist_ok=False)
        logs = run_jobs(tasks, predict, out, workers)
        if [r["id"] for r in logs] != t.ids:
            raise ValueError("Incomplete evaluations")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                fit=digest(m),
                control=digest(old),
                names=list(budget),
                parameters=budget,
                jobs_sha256=digest(logs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "fit"):
        p.add_argument(k, type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    if a.place:
        evaluate(a.kit, a.root, a.fit, a.place, a.workers)
    else:
        train(a.kit, a.root, a.fit)
