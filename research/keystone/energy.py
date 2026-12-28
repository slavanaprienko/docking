"""Learn one physical energy across all placements, then vote and refine.

A score is a single vector under the coefficient budget. The 306 force terms
are the fit from the corresponding training fold. Screening and verification
of written coordinates happen after the order is fixed.
"""

import argparse
from pathlib import Path
import numpy as np
from docking.rapids import cairn, ford, jade, sluice, sounding, wick
from docking.tributary import eddy
from research.rapids import course, current, loom
from research.quartz import pools
from research.tributary import flint
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import run_jobs
from . import library


def designs(names, group):
    rigid = [k for k in names if k.startswith("polar.")]
    respond = [k for k in names if k.startswith("response.")]
    if group == "polar":
        if len(rigid) != 58 or len(respond) != 34:
            raise ValueError("Incomplete polar terms")
        both = rigid + respond
        return {
            "fixed": (rigid, 0.03, 1),
            "induced": (both, 0.03, 1),
            "soft": (both, 0.09, 1),
            "tight": (both, 0.01, 1),
            "distance": (both, 0.03, 2),
            "broad": (both, 0.03, 3),
            "fixed-soft": (rigid, 0.09, 1),
            "fixed-tight": (rigid, 0.01, 1),
            "fixed-distance": (rigid, 0.03, 2),
        }
    raise ValueError(group)


def cases(t, root, pool, families):
    cases, meta = loom.data(t, root / pool, False)
    names, rows, hashes = library.extra(t, root, pool, families)
    records = {}
    for i, values in zip(t.ids, rows, strict=True):
        record = cases.pop(i)
        base = cairn.reduce_pairs(record.x)
        addon = library.read(i, values)
        if addon.shape != (len(base), len(names)):
            raise ValueError("Wrong extension shape")
        records[i] = loom.Alternative(
            np.column_stack((base, addon)),
            record.y,
            record.weight,
            record.measured,
            None,
        )
    return records, names, dict(search=meta, measurements=hashes)


def fit(t, rows, terms, group, final=False):
    def data(i):
        r = rows[i]
        return current.preference(r, r.x, r.measured)

    n = 373 + len(terms)
    eq = current.fold_equations(t, data, n, final=final)
    trials = designs(terms, group)
    specs = {}
    for name, (subset, ridge, loss) in trials.items():
        keep = list(range(373)) + [373 + terms.index(k) for k in subset]
        if len(set(keep)) != len(keep) or len(keep) + 306 >= 1000:
            raise ValueError("Wrong parameter budget")
        specs[name] = dict(
            keep=keep, ridge=ridge, loss=loss, parameters=len(keep) + 306
        )
    fits = {}
    stages = {0: (t.ids, [])} if final else dict(enumerate(t.folds, 1))
    for k, (allowed, check) in stages.items():
        g, rhs = eq[k]
        coefficients = {}
        for name, spec in specs.items():
            weights = flint.solve_score(
                (g, rhs[:, spec["loss"]]), spec["ridge"], spec["keep"]
            )
            coefficients[name] = weights[spec["keep"]].tolist()
        fits[str(k)] = dict(
            fit=digest(allowed), check=digest(check), vectors=coefficients
        )
    return dict(specs=specs, folds=fits)


def train(kit, root, out, families, group):
    with Training(kit) as t:
        rows, terms, meta = cases(t, root, "reach", families)
        print(
            "Learning from",
            len(rows),
            "cases,",
            sum(len(c.x) for c in rows.values()),
            "placements",
            flush=True,
        )
        models = fit(t, rows, terms, group)
        write(
            out,
            dict(
                data=t.provenance(),
                names=sounding.names() + terms,
                source=sha(__file__),
                group=group,
                raw=meta,
                families=families,
                **models,
            ),
        )


def verified(t, root, archive):
    methods = load(archive)
    families = methods["families"]
    records = []
    stamps = {}
    for pool in pools.POOLS:
        names, rows, stamps[pool] = library.extra(t, root, pool, families)
        if sounding.names() + names != methods["names"]:
            raise ValueError("Different measurements")
        records.append(rows)
    if (
        methods["data"] != t.provenance()
        or methods["source"] != sha(__file__)
        or methods["raw"]["measurements"] != stamps["reach"]
        or methods["raw"]["search"]["pool"]
        != digest(load(root / "reach/manifest.json"))
        or set(methods["folds"]) != set("12345")
    ):
        raise ValueError("Wrong training inputs")
    weights = {}
    for k, (fitset, check) in enumerate(t.folds, 1):
        f = methods["folds"][str(k)]
        if (
            f["fit"] != digest(fitset)
            or f["check"] != digest(check)
            or set(f["vectors"]) != set(methods["specs"])
        ):
            raise ValueError("Wrong fit assignment")
        weights[k] = {}
        for key, spec in methods["specs"].items():
            keep = spec["keep"]
            vector = np.array(f["vectors"][key])
            if (
                len(keep) + 306 != spec["parameters"]
                or spec["parameters"] >= 1000
                or len(vector) != len(keep)
                or not np.isfinite(vector).all()
            ):
                raise ValueError("Inconsistent energy model")
            weights[k][key] = (np.array(keep), vector)
    return (
        weights,
        list(zip(*records, strict=True)),
        dict(
            parameters={key: v["parameters"] for key, v in methods["specs"].items()},
            inputs=stamps,
            fit=digest(methods),
        ),
    )


def score_candidates(system, xyz, field, guard, force, score):
    modes = ford.Modes.select(system, xyz, score)
    _, _, avg = jade.choose(system, modes, "local")
    return wick.ease(system, guard.retract(field.step(avg, force, 1.0), 0.80), guard)


def predict(job):
    req, parts, weights, out = job
    system, xyz, x = pools.inputs(req)
    ext = np.concatenate([library.read(req.key, records) for records in parts])
    combined = np.column_stack((x, ext))
    field = eddy.Field(system)
    guard = sluice.Clearance(system)

    def decide(score):
        return score_candidates(system, xyz, field, guard, req.force, score)

    baseline = decide(x @ req.rank)
    # Compare against the original nested control to catch any change to the search.
    prior = req.root / "jasper" / (req.key + ".npz")
    with np.load(prior, allow_pickle=False) as f:
        if not np.array_equal(baseline, f["xyz"][f["outer"] == req.fold][0]):
            raise ValueError("Unmatched Jade baseline")
    points = [baseline] + [decide(combined[:, idx] @ v) for idx, v in weights.values()]
    return course.save(guard, out, req.key, req.fold, np.stack(points))


def run(kit, root, archive, out, workers):
    with Training(kit) as t:
        requests, meta = pools.roster(t, root)
        weights, parts, added = verified(t, root, archive)
        out.mkdir(exist_ok=False)
        jobs = [
            (r, p, weights[r.fold], out) for r, p in zip(requests, parts, strict=True)
        ]
        rows = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete predictions")
        write(
            out / "manifest.json",
            dict(
                **meta,
                **added,
                source=sha(__file__),
                names=["jade", *weights[1]],
                jobs_sha256=digest(rows),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "root", "archive"):
        p.add_argument(key, type=Path)
    p.add_argument("--place", type=Path)
    p.add_argument("--group", default="polar")
    p.add_argument("--families", nargs="+", default=["polar"])
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    if a.place:
        run(a.kit, a.root, a.archive, a.place, a.workers)
    else:
        train(a.kit, a.root, a.archive, a.families, a.group)
