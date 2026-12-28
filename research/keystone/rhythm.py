"""Measure search agreement on the three unlabeled pose pools before fitting."""

from pathlib import Path
import argparse
import numpy as np

from docking.keystone import chime
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_jobs, run_jobs, numeric_save
from . import dovetail


def code():
    return dict(
        measure=sha(chime.__file__),
        native=sha(Path(chime.__file__).with_name("chime.cpp")),
        combine=sha(dovetail.__file__),
        pack=sha(__file__),
    )


def record(job):
    args, out = job
    req = args[0]
    s, xyz, x, origin, _, _ = dovetail.inputs(args)
    names, support = chime.terms(s, xyz, origin, x[:, 0])
    pos = np.column_stack((x, support))
    if pos.shape != (len(xyz), 689) or not np.isfinite(pos).all():
        raise ValueError("Unmatched physical terms")
    fp = numeric_save(out / (req.key + ".npz"), xyz=xyz, x=pos)
    return dict(
        id=req.key,
        fold=req.fold,
        poses=len(xyz),
        counts=np.bincount(origin).tolist(),
        columns=digest(names),
        sha256=fp,
    )


def run(kit, root, out, workers):
    with Training(kit) as t:
        jobs, meta, _ = dovetail.sources(t, root)
        # No scores or labels enter the predictions stored here.
        out.mkdir(exist_ok=False)
        names = chime._chime.names()
        base = load(root / "shoal-fit.json")["names"]
        rows = run_jobs([(args, out) for args in jobs], record, out, workers)
        if [r["id"] for r in rows] != t.ids or not all(
            r["columns"] == digest(names) for r in rows
        ):
            raise ValueError("Incomplete measurement")
        write(
            out / "manifest.json",
            dict(
                **meta,
                code=code(),
                fitted=False,
                names=base + names,
                jobs_sha256=digest(rows),
            ),
        )
        print("Measured", sum(r["poses"] for r in rows), "poses", flush=True)


def verified(t, root):
    m = load(root / "rhythm/manifest.json")
    rows = read_jobs(root / "rhythm")
    jobs, meta, _ = dovetail.sources(t, root)
    if (
        m["fitted"]
        or m["code"] != code()
        or not all(m[k] == v for k, v in meta.items())
        or digest(rows) != m["jobs_sha256"]
    ):
        raise ValueError("Changed contact sources")
    names = chime._chime.names()
    if m["names"] != load(root / "shoal-fit.json")["names"] + names:
        raise ValueError("Changed measurements")
    for (req, _, alt, *_), r in zip(jobs, rows, strict=True):
        counts = [h["poses"] for _, h, _ in req.heads + alt.heads]
        if (
            req.key != r["id"]
            or req.fold != r["fold"]
            or r["counts"] != counts
            or r["poses"] != sum(counts)
            or r["columns"] != digest(names)
        ):
            raise ValueError("Missing starts")
    return rows, m, jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
