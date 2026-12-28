"""Generate a matched search and a ring ensemble solely on qualifying inputs.

All predictions for other queries are inherited from the Dovetail control.
No coordinates from answers are read during sampling. Evaluate the geometric
upper bound and the top pose separately.
"""

from pathlib import Path
import argparse
import numpy as np
from docking.keystone import chaplet, studio, origami, folio
from docking.tributary import chemistry, eddy
from docking.rapids import sluice
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import (
    read_case,
    read_jobs,
    run_jobs,
    numeric_save,
    packet,
)
from research.rapids import course
from . import motif, rhythm, paper, anchor


def shapes(job):
    kit, folder, query, i = job
    s = chemistry.prepare(*packet(kit).inputs(i))
    if not chaplet.cyclic(s):
        return dict(id=query, selected=-1)
    xyz, info = chaplet.choose(s)
    fp = numeric_save(
        folder / (query + ".npz"),
        xyz=np.array(xyz) if xyz else np.empty((0, len(s.edges), 3)),
    )
    return dict(id=query, sha256=fp, **info)


def search(job):
    kit, root, folder, item, query, params, prior, idx, out = job
    i = item["id"]
    if query["selected"] < 0:
        x = read_case(root / "dovetail", prior)["xyz"][idx]
        fp = numeric_save(out / (i + ".npz"), xyz=np.stack([x, x, x]))
        return dict(
            id=i,
            fold=item["fold"],
            sha256=fp,
            poses=3,
            extra=0,
            steric=[prior["steric"][idx]] * 3,
        )
    s = chemistry.prepare(*packet(kit).inputs(i))
    raw = read_case(root / "rhythm", item)
    shapes = read_case(folder, query)["xyz"]
    f, g = eddy.Field(s), sluice.Clearance(s)
    w, motion = params
    model = w["shell-tight"]
    old = raw["xyz"]
    oldx = np.ascontiguousarray(raw["x"][:, :609])
    top = [motif.choose(s, f, g, motion, old, oldx @ model)[0]]
    anchor.verify(top[0], read_case(root / "dovetail", prior)["xyz"][idx])
    blocks = []
    for key in ("reseed", "alternate"):
        if not len(shapes):
            blocks.append(np.empty((0, *old.shape[1:])))
            top.append(top[0])
            continue
        variants = {
            j: s.ligand[:, :3] if key == "reseed" else x for j, x in enumerate(shapes)
        }
        configs = {j: (j, dict(studio.SHORT, seed=2201 + 17 * j)) for j in variants}
        xyz, x, _, _ = studio.candidates(s, variants, configs)
        full = np.concatenate([old, xyz])
        z = np.concatenate([oldx, x]) @ model
        top.append(motif.choose(s, f, g, motion, full, z)[0])
        blocks.append(xyz)
    fp = numeric_save(
        folder / (i + ".npz"), initial=old, reseed=blocks[0], alternate=blocks[1]
    )
    r = course.save(g, out, i, item["fold"], np.stack(top))
    r.update(extra=len(shapes), pool=fp)
    return r


def run(kit, root, out, workers):
    with Training(kit) as t:
        rows, meta, _ = rhythm.verified(t, root)
        weights, proof = motif.folds(
            t, root / "anchor", surface=root / "shoal-fit.json"
        )
        prior = load(root / "dovetail/manifest.json")
        controls = read_jobs(root / "dovetail")
        if (
            prior["jobs_sha256"] != digest(controls)
            or prior["data"] != t.provenance()
            or [r["id"] for r in controls] != t.ids
        ):
            raise ValueError("Wrong control")
        out.mkdir(exist_ok=False)
        folder = out / "starts"
        folder.mkdir()
        cache = run_jobs(
            [(kit, folder, q, k) for q, k in paper.unique(t).items()],
            shapes,
            folder,
            workers,
        )
        candidates = {r["id"]: r for r in cache}
        queries = {i: candidates[t.data.rows[i]["files"]["query.sdf"]] for i in t.ids}
        print(
            "Unique input counts",
            sum(r["selected"] >= 0 for r in cache),
            sum(r["selected"] > 0 for r in cache),
            sum(max(0, r["selected"]) for r in cache),
            flush=True,
        )
        jobs = [
            (
                kit,
                root,
                folder,
                r,
                queries[r["id"]],
                weights[r["fold"]],
                c,
                prior["names"].index("strong"),
                out,
            )
            for r, c in zip(rows, controls, strict=True)
        ]
        saved = run_jobs(jobs, search, out, workers)
        if [r["id"] for r in saved] != t.ids:
            raise ValueError("Missing cases")
        names = ["strong", "ring-reseed", "ring-alternate"]
        write(
            out / "manifest.json",
            dict(
                source=sha(__file__),
                code={
                    m.__name__: sha(m.__file__)
                    for m in (origami, folio, studio, chaplet)
                },
                shapes=digest(cache),
                data=t.provenance(),
                control=digest(prior),
                inputs=digest(meta),
                energy=proof,
                names=names,
                parameters={k: 915 for k in names},
                jobs_sha256=digest(saved),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=10)
    run(**vars(p.parse_args()))
