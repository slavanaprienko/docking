"""Test a different seed and an alternate conformation at matched effort."""

from pathlib import Path
import argparse
import numpy as np

from docking.tributary import eddy
from docking.rapids import sluice, ford
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import run_jobs
from research.quartz import pools
from research.rapids import course
from . import views, anchor, folio

# In that order. Both columns of each pair spend identical numbers of starts.
TRIALS = {
    "pike": (2,),
    "folio": (3,),
    "pike-short": (0, 2),
    "folio-short": (0, 3),
    "pike-long": (1, 2),
    "folio-long": (1, 3),
    "pike-plus": (0, 1, 2),
    "folio-plus": (0, 1, 3),
    "all": (0, 1, 2, 3),
}


def validate(t, root):
    a, b = (load(root / name / "manifest.json") for name in ("pike", "folio"))
    if (
        a["data"] != t.provenance()
        or b["data"] != t.provenance()
        or a["settings"] != b["settings"]
        or a["settings"] != folio.SETTINGS
        or b["control"] != digest(a)
        or b["command_sha256"] != sha(folio.__file__)
        or b["conformer"] != sha(folio.folio.__file__)
    ):
        raise ValueError("Unmatched alternate search")
    return digest(a), digest(b)


def across(system, xyz, values, origin, field, guard, force, weight):
    # Ask each search to vote once. The geometric mean rewards agreement.
    # Add a small background to soften a missing conformation in one search.
    active = []
    for i in np.unique(origin):
        take = np.flatnonzero(origin == i)
        active.extend(take[np.argsort(-values[take], kind="stable")[:24]])
    active = np.asarray(active)
    pts = xyz[active]
    z = (values[active] - values[active].max()) / max(0.05, np.std(values))
    m = ford.Modes(pts, active, z, ford.pair_distances(pts, system.symmetry))
    p = m.weights(2.5)
    group = origin[active]
    kinds = np.unique(group)
    by_search = []
    spread = np.exp(-0.5 * m.d2 / (1.05**2))
    for k in kinds:
        mass = p * (group == k)
        by_search.append(spread @ mass / max(1e-16, mass.sum()))
    evidence = np.stack(by_search)
    utility = (1.0 - weight) * np.log(1e-6 + spread @ p) + weight * np.log(
        0.01 + evidence
    ).mean(0)
    x = m.mean(system, int(utility.argmax()), 1.25, 2.0)
    return views.finish(system, field, guard, force, x)


def predict(job):
    req, new, out = job
    s, base, x = pools.inputs(req)
    _, other, x1 = pools.inputs(new)
    xyz = np.concatenate([base, other])
    origin = np.repeat(np.arange(4), [r["poses"] for _, r, _ in req.heads + new.heads])
    g = sluice.Clearance(s)
    f = eddy.Field(s)
    values = np.concatenate([x, x1]) @ req.rank
    seq = [views.control(s, base, x, req, f, g)]
    for selection in TRIALS.values():
        mask = np.isin(origin, selection)
        seq.append(views.focus(s, xyz[mask], values[mask], f, g, req.force, "density"))
    for selection in (TRIALS["pike-plus"], TRIALS["folio-plus"], TRIALS["all"]):
        mask = np.isin(origin, selection)
        for weight in (0.35, 1.0):
            seq.append(
                across(
                    s, xyz[mask], values[mask], origin[mask], f, g, req.force, weight
                )
            )
    return course.save(g, out, req.key, req.fold, np.stack(seq))


def coverage(t, root, record):
    targets, stamp = pools.targets(t, root, (*pools.POOLS, "pike", "folio"))
    count = {
        k: [r["poses"] for _, r, _ in a.heads + b.heads] for k, (a, b) in record.items()
    }
    values = {}
    for role in ("cross", "redock"):
        ids = [i for i in t.ids if t.data.rows[i]["task"] == role]
        values[role] = {}
        schemes = {"jade": (0, 1), **TRIALS}
        for k, ix in schemes.items():
            best = []
            for i in ids:
                ds = targets[i]
                grp = np.repeat(np.arange(4), count[i])
                if len(ds) != len(grp):
                    raise ValueError("Different lengths")
                best.append(ds[np.isin(grp, ix)].min())
            values[role][k] = dict(
                cases=len(ids),
                within_2=int(np.sum(np.array(best) <= 2.0)),
                within_1=int(np.sum(np.array(best) <= 1.0)),
            )
    return dict(geometry=values, sources=stamp)


def run(kit, root, out, workers):
    with Training(kit) as t:
        validate(t, root)
        base, meta = anchor.roster(t, root)
        extra, info = pools.roster(t, root, ("pike", "folio"))
        if any(
            a.key != b.key or a.fold != b.fold for a, b in zip(base, extra, strict=True)
        ):
            raise ValueError("Search correspondence")
        out.mkdir(exist_ok=False)
        specs = list(zip(base, extra, strict=True))
        jobs = [(a, b, out) for a, b in specs]
        rows = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete predictions")
        names = [
            "jade",
            *TRIALS,
            *[n + "-" + w for n in ("pike", "folio", "all") for w in ("mix", "agree")],
        ]
        write(
            out / "manifest.json",
            dict(
                **meta,
                names=names,
                extra=info["pools"],
                source=sha(__file__),
                placement=sha(views.__file__),
                jobs_sha256=digest(rows),
            ),
        )
        diagnostic = coverage(t, root, {a.key: (a, b) for a, b in specs})
        write(out / "coverage.json", diagnostic)
        print(diagnostic["geometry"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for col in ("kit", "root", "out"):
        p.add_argument(col, type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
