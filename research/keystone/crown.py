"""Crown. Does deeper sampling on several ligand shapes help the same energy?"""

import argparse
from pathlib import Path
import numpy as np

from docking.keystone import dovetail, filament
from docking.rapids import sluice
from docking.tributary import chemistry, eddy
from research.rapids import course
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet, read_case, read_jobs, run_jobs
from . import anchor, canopy, fanfare, motif, rhythm

ORIGINAL = ("first", "reach", "folio")
LONG = tuple(canopy.canopy.CONFIG)
SEARCHES = (*ORIGINAL, *LONG)
GROUPS = {
    "original": ORIGINAL,
    "long": LONG,
    "four": ("reach", *LONG),
    "six": SEARCHES,
    "new": ("alternate-long", "extra-long"),
    "base": ("reach", "alternate-long", "extra-long"),
    "pair": ("reach", "alternate-long"),
    "light": (*ORIGINAL, "extra-long"),
}
METHODS = {
    **{f"surface-{key}": ("shell-tight", v) for key, v in GROUPS.items()},
    **{f"cover-{key}": ("cover", GROUPS[key]) for key in ("long", "four", "six")},
}
FULL = {
    "surface-original",
    "surface-long",
    "surface-four",
    "surface-six",
    "surface-base",
    "cover-four",
    "cover-six",
}


def names(parameters, costs):
    desc = {}
    for k, (name, _) in METHODS.items():
        desc.update(fanfare.expand({k: parameters[name]}, costs if k in FULL else {}))
    if len(desc) != len(METHODS) + len(FULL) * len(costs):
        raise ValueError("Repeated method")
    return desc


def read(root, old, new):
    v = read_case(root / "rhythm", old)
    u = read_case(root / "canopy", new)
    counts = [*old["counts"], *new["counts"]]
    branches = np.repeat(np.arange(len(SEARCHES)), counts)
    xyz = np.concatenate([v["xyz"], u["xyz"]])
    x = np.concatenate([v["x"][:, :609], u["x"]])
    if (
        old["id"] != new["id"]
        or len(branches) != len(xyz)
        or x.shape != (len(xyz), 609)
    ):
        raise ValueError("Incomplete higher-budget search")
    return xyz, x, branches


def predict(task):
    kit, root, old, new, control, pos, model, rules, out = task
    s = chemistry.prepare(*packet(kit).inputs(old["id"]))
    p, f, g = s.native(), eddy.Field(s), sluice.Clearance(s)
    xyz, x, branches = read(root, old, new)
    weights, force = model
    chosen, selection = [], []
    for k, (key, parts) in METHODS.items():
        mask = np.isin(branches, [SEARCHES.index(b) for b in parts])
        w = weights[key]
        points = xyz[mask]
        design = np.ascontiguousarray(x[mask])
        if k not in FULL:
            pose, _ = motif.choose(s, f, g, force, points, design @ w)
            chosen.append(pose)
            selection.append(0)
            continue
        poses, features, labels, _, _ = dovetail.table(
            s, p, f, g, points, design, w, force
        )
        choices = [0] + [
            filament.pick(features, labels, v, m) for v, m in rules.values()
        ]
        chosen.extend(poses[choices])
        selection.extend(choices)
    expected = read_case(root / "braid", control)["xyz"]
    for j, idx in enumerate(pos):
        anchor.verify(chosen[j], expected[idx])
    return course.save(
        g, out, old["id"], old["fold"], np.stack(chosen), choices=selection
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        old, meta, _ = rhythm.verified(t, root)
        new, grown = canopy.verified(t, root)
        models, terms = motif.folds(t, root / "anchor", surface=root / "shoal-fit.json")
        rules, costs = fanfare.selectors(t, root)
        reference = load(root / "braid/manifest.json")
        prev = read_jobs(root / "braid")
        if (
            reference["data"] != t.provenance()
            or reference["models"] != fanfare.FITS["braid"]
            or reference["jobs_sha256"] != digest(prev)
            or [(r["id"], r["fold"]) for r in old]
            != [(r["id"], r["fold"]) for r in prev]
        ):
            raise ValueError("Changed control predictions")
        params = names(terms["parameters"], costs)
        controls = [
            "strong",
            *(v for source, v in fanfare.STYLES.values() if source == "braid"),
        ]
        if list(params)[:3] != [
            "surface-original",
            "surface-original-ridge",
            "surface-original-pair",
        ]:
            raise ValueError("Changed incumbent controls")
        pos = [reference["names"].index(n) for n in controls]
        jobs = [
            (kit, root, r, b, c, pos, models[r["fold"]], rules[r["fold"]], out)
            for r, b, c in zip(old, new, prev, strict=True)
        ]
        out.mkdir(exist_ok=False)
        records = run_jobs(jobs, predict, out, workers)
        if [r["id"] for r in records] != t.ids or any(
            r["poses"] != len(params) for r in records
        ):
            raise ValueError("Missing placements")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                terms=terms,
                table=sha(dovetail.__file__),
                choice=sha(filament.__file__),
                selections=fanfare.FITS,
                control=digest(reference),
                pools=[digest(meta), digest(grown)],
                settings=METHODS,
                names=list(params),
                parameters=params,
                jobs_sha256=digest(records),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=16)
    run(**vars(p.parse_args()))
