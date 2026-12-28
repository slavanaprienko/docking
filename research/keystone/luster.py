"""Training-only supervision for partial recovery of an experimental interface.

Distances and pose labels enter this module after candidate generation. The
deployed model will still be a single energy plus the original motion field.
There is no native ligand or saved contact lookup in inference.
"""

import argparse
from pathlib import Path

import numpy as np
from docking.tributary import chemistry
from research.tributary.kit import Training, load, write, digest, sha
from research.tributary.sample import (
    read_jobs,
    read_case,
    run_jobs,
    packet,
    numeric_save,
)

NAMES = ("atom", "core", "shell", "reach", "polar")


def local(s, xyz, truth):
    n = len(s.ligand)
    if (
        xyz.shape[1:] != (n, 3)
        or truth.shape != (n, 3)
        or not np.isfinite(truth).all()
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Incomplete coordinates")
    ref = truth[0]
    a = xyz - ref
    b = truth[np.asarray(s.symmetry)] - ref
    # Use the same whole-ligand symmetry for all local terms, with no alignment.
    pick = (a.reshape(len(xyz), -1) @ b.reshape(len(b), -1).T).argmax(1)
    matched = b[pick] + ref
    # Reorder each proposal instead, so that the native contact list is constant.
    inverse = np.argsort(np.asarray(s.symmetry), axis=1)
    pts = xyz[np.arange(len(xyz))[:, None], inverse[pick]]
    dd = ((pts - truth) ** 2).sum(2)
    if not np.allclose(
        dd.sum(1), ((xyz - matched) ** 2).sum((1, 2)), atol=1e-7, rtol=1e-10
    ):
        raise ValueError("Inconsistent symmetry mapping")
    protein = s.protein[:, :3]
    dist = np.linalg.norm(truth[:, None] - protein[None, :], axis=2)
    ia, ib = np.nonzero(dist < 5.25)
    atom = np.exp(-0.5 * dd / (1.40**2))
    coverage = atom.mean(1)
    if not len(ia):
        return np.repeat(coverage[:, None], len(NAMES), axis=1)
    baseline = dist[ia, ib]
    anchor = 1.0 / (1.0 + np.exp((baseline - 4.0) / 0.55))
    # Each atom has a finite influence even when it contacts many neighbors.
    dense = np.bincount(ia, weights=anchor, minlength=n)
    central = np.sqrt(0.05 + dense)
    core = atom @ (central / central.sum())
    w = anchor / central[ia]
    w /= w.sum()
    polar = np.isin(s.ligand[ia, 3], [3, 4, 5, 6, 7, 8, 9, 15, 16]) & np.isin(
        s.protein[ib, 3], [3, 4, 5, 6, 7, 8, 9, 14, 15, 16]
    )
    special = w * (0.15 + 2.85 * polar)
    special /= special.sum()
    changes = np.linalg.norm(pts[:, ia] - protein[ib], axis=2) - baseline
    close = np.exp(-0.5 * (changes / 0.85) ** 2)
    # The second measure scores displacement of the contact vector as a whole.
    vector = np.exp(-0.5 * dd[:, ia] / 1.25**2)
    return np.column_stack(
        (
            coverage,
            core,
            close @ w,
            (0.5 * close + 0.5 * vector) @ w,
            (close * vector) @ special,
        )
    )


def measure(task):
    kit, root, r, out = task
    t = packet(kit)
    i = r["id"]
    s = chemistry.prepare(*t.inputs(i))
    pts = read_case(root / "rhythm", r)["xyz"]
    truth = np.asarray(t.targets.example(t.data, i).coordinates)
    y = local(s, pts, truth)
    if (
        y.shape != (r["poses"], len(NAMES))
        or not np.isfinite(y).all()
        or y.min() < -1.0e-9
        or y.max() > 1.0 + 1.0e-9
    ):
        raise ValueError("Invalid contact label")
    code = numeric_save(out / (i + ".npz"), y=y.astype("f"))
    return dict(id=i, poses=len(y), sha256=code, pool_sha256=r["sha256"])


def run(kit, root, out, workers):
    with Training(kit) as t:
        m = load(root / "rhythm/manifest.json")
        rows = read_jobs(root / "rhythm")
        if (
            m["data"] != t.provenance()
            or m["fitted"]
            or m["jobs_sha256"] != digest(rows)
            or [r["id"] for r in rows] != t.ids
        ):
            raise ValueError("Changed training predictions")
        out.mkdir(exist_ok=False)
        jobs = run_jobs([(kit, root, r, out) for r in rows], measure, out, workers)
        if [r["id"] for r in jobs] != t.ids:
            raise ValueError("Incomplete targets")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                pool=digest(m),
                labels=list(NAMES),
                source=sha(__file__),
                jobs_sha256=digest(jobs),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
