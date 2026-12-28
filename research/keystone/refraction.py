"""Refraction. Do local stability scores transfer to a different shape ensemble?"""

import argparse
from pathlib import Path
import numpy as np

from docking.keystone import dovetail, filament, resonance
from docking.rapids import sluice
from docking.tributary import chemistry, eddy
from research.rapids import course
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet, read_case, read_jobs, run_jobs
from . import anchor, atlas, fanfare, motif

PRIOR = "719d73b36ac1780d2d0d17b1d6685a0a2f1049a325d35b4964a0adef8e8082c9"
MODES = ("surface-all", "surface-twice", "surface-three")
VARIANTS = {
    "shift": "overall-duel-5",
    "component": "component-duel-5",
    "full": "full-pair-9",
}


def coefficients(t, folder):
    models = load(folder / "parallax/fits.json")
    if digest(models) != PRIOR or models["train"] != t.provenance():
        raise ValueError("Changed stability fits")
    previous, counts = fanfare.selectors(t, folder)
    out = {k: {"mixed": v["mixed"]} for k, v in previous.items()}
    cost = {"mixed": counts["mixed"]}
    for tag, name in VARIANTS.items():
        field = models["models"][name]
        cost[tag] = field["parameters"] - 915
        for k, rules in out.items():
            w = field["coefficients"][str(k)]
            if len(w) != cost[tag] or set(w) != {"switch", *field["columns"]}:
                raise ValueError("Unknown stability model")
            rules[tag] = (w, field["settings"]["limit"])
    return out, cost


def predict(job):
    kit, root, r, control, ref, model, rules, out = job
    s = chemistry.prepare(*packet(kit).inputs(r["id"]))
    p, f, g = s.native(), eddy.Field(s), sluice.Clearance(s)
    raw = read_case(root / "atlas", r)
    origin = motif.membership(r["counts"])
    prior = read_case(root / "fanfare", control)["xyz"]
    selected = []
    choices = []
    rank, force = model
    for mode, (i, j) in zip(MODES, ref, strict=True):
        k, parts = motif.TRIALS[mode]
        keep = motif.subset(origin, parts)
        xyz, x = raw["xyz"][keep], np.ascontiguousarray(raw["x"][keep])
        fixed, v, names, _, _ = dovetail.table(s, p, f, g, xyz, x, rank[k], force)
        extra = resonance.measure(s, p, fixed, rank[k])
        terms = names + resonance.NAMES
        data = np.column_stack((v, extra))
        take = [0] + [filament.pick(data, terms, w, m) for w, m in rules.values()]
        anchor.verify(fixed[0], prior[i])
        anchor.verify(fixed[take[1]], prior[j])
        selected.extend(fixed[take])
        choices.extend(take)
    return course.save(
        g, out, r["id"], control["fold"], np.stack(selected), choices=choices
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        rows, meta = atlas.verified(t, root, root / "atlas")
        models, proof = motif.folds(t, root / "fits")
        selectors, cost = coefficients(t, root / "fits")
        m = load(root / "fanfare/manifest.json")
        old = read_jobs(root / "fanfare")
        fold = {i: k for k, (_, held) in enumerate(t.folds, 1) for i in held}
        if (
            m["data"] != t.provenance()
            or digest(old) != m["jobs_sha256"]
            or m["source"] != sha(fanfare.__file__)
            or m["selections"] != fanfare.FITS
            or [(r["id"], r["fold"]) for r in old] != [(i, fold[i]) for i in t.ids]
        ):
            raise ValueError("Different control set")
        names = fanfare.expand({n: 915 for n in MODES}, cost)
        pos = [(m["names"].index(n), m["names"].index(n + "-mixed")) for n in MODES]
        tasks = [
            (kit, root, r, prior, pos, models[fold[i]], selectors[fold[i]], out)
            for r, prior, i in zip(rows, old, t.ids, strict=True)
        ]
        out.mkdir(exist_ok=False)
        jobs = run_jobs(tasks, predict, out, workers)
        if [j["id"] for j in jobs] != t.ids or any(
            j["poses"] != len(names) for j in jobs
        ):
            raise ValueError("Missing locations")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                source=sha(__file__),
                surface=proof,
                choices=PRIOR,
                method=sha(resonance.__file__),
                settings=MODES,
                inputs=digest(meta),
                control=digest(m),
                names=list(names),
                parameters=names,
                jobs_sha256=digest(jobs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
