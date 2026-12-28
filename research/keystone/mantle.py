"""Mantle. Build nested training lists after six independent searches.

Use one fold exclusion for a check prediction, two simultaneous exclusions
for each internal training example. The first placement and the transferred
selector must reproduce the earlier Crown predictions.
"""

import argparse
from pathlib import Path
import numpy as np
from docking.keystone import dovetail, filament, resonance, trellis
from docking.rapids import sluice
from docking.tributary import eddy, chemistry
from research.rapids import delta
from research.tributary.kit import Training, digest, sha, write, load
from research.tributary.sample import packet, run_jobs, numeric_save, read_case
from . import anchor, motif, fanfare, rhythm, canopy, lattice, crown


def code():
    return {
        m.__name__: sha(m.__file__)
        for m in (dovetail, filament, resonance, trellis, crown)
    } | {
        "kernel": sha(Path(trellis.__file__).with_suffix(".cpp")),
        "source": sha(__file__),
    }


def generate(job):
    kit, root, a, b, prior, index, models, choice, first, out = job
    i = a["id"]
    s = chemistry.prepare(*packet(kit).inputs(i))
    p, f, g = s.native(), eddy.Field(s), sluice.Clearance(s)
    xyz, x, _ = crown.read(root, a, b)
    old = read_case(root / "crown", prior)["xyz"]
    table = []
    placements = []
    groups = []
    labels = None
    for k, (score, motion) in models.items():
        fixed, v, n, _, _ = dovetail.table(s, p, f, g, xyz, x, score, motion)
        if k == a["fold"]:
            anchor.verify(fixed[0], old[index[0]])
            anchor.verify(fixed[filament.pick(v, n, *choice)], old[index[1]])
        explain, extra = trellis.measure(s, fixed)
        stability = resonance.measure(s, p, fixed, score)
        vocab = n + explain + resonance.NAMES
        if labels is not None and labels != vocab:
            raise ValueError("Changed vocabulary")
        labels = vocab
        table.append(np.column_stack([v, extra, stability]))
        placements.append(fixed)
        groups.extend([k] * len(fixed))
    if first:
        write(out / "names.json", labels)
    fp = numeric_save(
        out / (i + ".npz"),
        xyz=np.concatenate(placements),
        x=np.concatenate(table),
        outer=np.array(groups, dtype=np.int8),
    )
    return dict(
        id=i, fold=a["fold"], columns=digest(labels), poses=len(groups), sha256=fp
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        old, m, _ = rhythm.verified(t, root)
        new, b = canopy.verified(t, root)
        ref, prev = delta.records(t, root / "crown")
        outer, proof = motif.folds(t, root / "anchor", surface=root / "shoal-fit.json")
        inner, members, stamp = lattice.verified(t, root)
        rules, _ = fanfare.selectors(t, root)
        if (
            ref["pools"] != [digest(m), digest(b)]
            or ref["selections"] != fanfare.FITS
            or ref["source"] != sha(crown.__file__)
        ):
            raise ValueError("Wrong Crown control")
        pos = [ref["names"].index("surface-six" + v) for v in ("", "-mixed")]
        jobs = []
        for i, r, z, v in zip(t.ids, old, new, prev, strict=True):
            k = r["fold"]
            if (
                k != v["fold"]
                or k in members[i]
                or not i == v["id"] == r["id"] == z["id"]
            ):
                raise ValueError("Roster mismatch")
            models = {k: (outer[k][0][lattice.ENERGY], outer[k][1])}
            for other in sorted(members[i]):
                models[other] = inner[tuple(sorted((other, k)))]
            jobs.append(
                (kit, root, r, z, v, pos, models, rules[k]["mixed"], i == t.ids[0], out)
            )
        out.mkdir(exist_ok=False)
        rows = run_jobs(jobs, generate, out, workers)
        labels = load(out / "names.json")
        if (
            [r["id"] for r in rows] != t.ids
            or any(r["columns"] != digest(labels) for r in rows)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError("Missing or inconsistent rows")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                code=code(),
                nested=stamp,
                outer=proof,
                member=digest(members),
                control=digest(ref),
                names=labels,
                jobs_sha256=digest(rows),
            ),
        )
        print(
            sum(r["poses"] for r in rows),
            "refined orientations",
            len(labels),
            "terms",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=22)
    run(**vars(p.parse_args()))
