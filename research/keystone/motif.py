"""Which starting geometries help when attempt counts and scoring are held fixed?"""

from pathlib import Path
import argparse
import numpy as np

from docking.keystone import studio
from docking.rapids import sluice, ford
from docking.tributary import eddy, chemistry
from research.rapids import course
from research.quartz import pools
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_case, read_jobs, run_jobs, packet
from . import anchor, atlas, shoal, views

# Training-only fold scores already used by the earlier surface study.
SURFACE = "636f84b488769391443dba4de668d4f455ee422a7a74d4863336dbed48b575d6"

BASE = ("first", "reach")
EXTRA = ("folio", "polish", "spare")
PANELS = {
    "control": BASE,
    **{f"plus-{b}": (*BASE, b) for b in EXTRA},
    **{f"reach-{b}": ("reach", b) for b in EXTRA},
    "twice": (*BASE, "folio", "spare"),
    "both": (*BASE, "folio", "polish"),
    "other": (*BASE, "polish", "spare"),
    "three": EXTRA,
    "all": (*BASE, *EXTRA),
    "reach": ("reach",),
    "first": ("first",),
    **{b: (b,) for b in EXTRA},
}
TRIALS = {
    **{
        f"jade-{k}": ("jade", s)
        for k, s in PANELS.items()
        if k
        in (
            "control",
            "plus-folio",
            "plus-polish",
            "plus-spare",
            "twice",
            "both",
            "all",
        )
    },
    **{f"surface-{k}": ("shell-tight", s) for k, s in PANELS.items()},
    **{
        f"cover-{k}": ("cover", PANELS[k])
        for k in ("plus-folio", "plus-polish", "plus-spare", "all")
    },
}


def folds(t, folder, *, surface=None):
    rank = folder / "jade" / (pools.JADE + ".json")
    force = folder / "eddy/weights.json"
    record = load(surface if surface is not None else folder / "shoal-fit.json")
    if (
        sha(rank) != anchor.RANK
        or sha(force) != anchor.FORCE
        or digest(record) != SURFACE
        or record["source"] != sha(shoal.__file__)
        or record["data"] != t.provenance()
        or record["extended"]
    ):
        raise ValueError("Unrecognized fixed training fits")
    names, specs = shoal.schema(record["names"][373:], False)
    if record["names"] != names or record["specs"] != specs:
        raise ValueError("Changed vocabulary")
    a, b = load(rank)["folds"], load(force)
    models = {}
    for k, (fit, check) in enumerate(t.folds, 1):
        raw = a[str(k)]
        field = record["models"][str(k)]
        if any(
            r["fit"] != digest(fit) or r["check"] != digest(check) for r in (raw, field)
        ):
            raise ValueError("Mismatched scoring fold")
        coefs = {"jade": np.array(raw["coefficients"])}
        force = np.array(b[str(k)]["0.02"])
        if len(coefs["jade"]) != 373 or len(force) != 306:
            raise ValueError("Incomplete control")
        for key, spec in specs.items():
            v = np.zeros(len(names))
            idx = spec["columns"]
            if len(idx) != len(field["coeff"][key]):
                raise ValueError("Incomplete energy")
            v[idx] = field["coeff"][key]
            coefs[key] = v
        if any(not np.isfinite(x).all() for x in [*coefs.values(), force]):
            raise ValueError("Non-finite score")
        models[k] = coefs, force
    return models, dict(
        models=dict(rank=anchor.RANK, force=anchor.FORCE, score=SURFACE),
        variables=digest(names),
        parameters={"jade": 679, **{k: s["parameters"] for k, s in specs.items()}},
    )


def membership(counts):
    if set(counts) != set(studio.CONFIG) or any(
        counts[b] < 1 or counts[b] > cfg["limit"]
        for b, (_, cfg) in studio.CONFIG.items()
    ):
        raise ValueError("Unexpected search counts")
    return np.repeat(np.arange(len(counts)), [counts[b] for b in studio.CONFIG])


def subset(origin, parts):
    table = list(studio.CONFIG)
    return np.isin(origin, [table.index(b) for b in parts])


def choose(s, f, g, force, xyz, z):
    modes = ford.Modes.select(s, xyz, z)
    j = modes.expected(1.05, 2.5).argmax()
    x = modes.mean(s, int(j), 1.25, 2.0)
    return views.finish(s, f, g, force, x), int(modes.indices[j])


def predict(task):
    kit, root, row, fold, model, prior, out = task
    s = chemistry.prepare(*packet(kit).inputs(row["id"]))
    f = eddy.Field(s)
    g = sluice.Clearance(s)
    data = read_case(root / "atlas", row)
    xyz, x = data["xyz"], data["x"]
    branches = membership(row["counts"])
    if x.shape != (len(xyz), 609) or len(xyz) != len(branches):
        raise ValueError("Unmatched pool")
    rank, force = model
    scores = {
        k: np.ascontiguousarray(x[:, : len(rank[k])]) @ rank[k]
        for k in {name for name, _ in TRIALS.values()}
    }
    selected = []
    origin = []
    for key, parts in TRIALS.values():
        mask = subset(branches, parts)
        point, j = choose(s, f, g, force, xyz[mask], scores[key][mask])
        selected.append(point)
        origin.append(int(branches[mask][j]))
    ref, indices = prior
    original = read_case(root / "concert", ref)["xyz"]
    for k, idx in enumerate(indices):
        anchor.verify(selected[k], original[idx])
    return course.save(g, out, row["id"], fold, np.stack(selected), origin=origin)


def control(t, root):
    prior = load(root / "concert/manifest.json")
    prev = read_jobs(root / "concert")
    if (
        prior["data"] != t.provenance()
        or prior["jobs_sha256"] != digest(prev)
        or [r["id"] for r in prev] != t.ids
    ):
        raise ValueError("Unmatched control")
    indices = [prior["names"].index(n) for n in ("jade", "folio-plus")]
    if list(TRIALS)[:2] != ["jade-control", "jade-plus-folio"]:
        raise ValueError("Unexpected controls")
    return [(r, indices) for r in prev], digest(prior)


def run(kit, root, out, workers):
    with Training(kit) as t:
        originals, replay = control(t, root)
        models, proof = folds(t, root / "fits")
        rows, meta = atlas.verified(t, root, root / "atlas")
        part = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
        if any(r["names"] != proof["variables"] for r in rows):
            raise ValueError("Wrong score features")
        out.mkdir(exist_ok=False)
        tasks = [
            (kit, root, r, part[i], models[part[i]], old, out)
            for i, r, old in zip(t.ids, rows, originals, strict=True)
        ]
        jobs = run_jobs(tasks, predict, out, workers)
        if [job["id"] for job in jobs] != t.ids:
            raise ValueError("Incomplete roster")
        counts = {k: proof["parameters"][e] for k, (e, _) in TRIALS.items()}
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                inputs=digest(meta),
                control=replay,
                terms=proof,
                source=sha(__file__),
                names=list(TRIALS),
                trials=TRIALS,
                parameters=counts,
                jobs_sha256=digest(jobs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=9)
    run(**vars(p.parse_args()))
