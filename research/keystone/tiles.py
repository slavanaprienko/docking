"""Compute per-case atom regression statistics for each ligand atom class.

Training labels assign a single permutation to the complete molecule. No
atom can independently choose a more convenient symmetry match. The fit
can only consume a case's equations inside an allowed fold.
"""

import argparse
from pathlib import Path
import numpy as np

from docking.tributary import chemistry
from docking.keystone import fresco
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet, read_case, numeric_save, run_jobs
from research.tributary.training import checked_table
from . import rhythm

LABELS = ["whole", "atom", "inside", "contact"]


def local(s, xyz, truth):
    if (
        not np.isfinite(truth).all()
        or truth.shape != xyz.shape[1:]
        or xyz.shape[1:] != (len(s.ligand), 3)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Changed reference")
    # Center both coordinates at one common origin for numerical stability.
    maps = np.asarray(s.symmetry)
    a = xyz - truth[0]
    b = (truth - truth[0])[maps]
    idx = (a.reshape(len(xyz), -1) @ b.reshape(len(b), -1).T).argmax(1)
    ref = maps[idx]
    d2 = np.square(xyz - truth[ref]).sum(2)
    near = np.exp(-0.5 * d2 / 1.4**2)
    inside = (d2 <= 4.0).astype(float)
    full = np.repeat(
        np.exp(-0.5 * d2.mean(1, keepdims=True) / 1.4**2), len(truth), axis=1
    )
    atoms = s.protein[:, :3]
    r2 = np.square(truth[:, None] - atoms).sum(-1)
    k = min(len(atoms), 5)
    j = np.argpartition(r2, k - 1, axis=1)[:, :k]
    start = np.sqrt(np.take_along_axis(r2, j, axis=1))
    weight = np.exp(-0.5 * (start / 4.0) ** 2)
    weight /= np.maximum(1.0e-10, weight.sum(1, keepdims=True))
    contact = np.zeros_like(near)
    for u in range(k):
        displaced = np.linalg.norm(xyz - atoms[j[:, u][ref]], axis=-1)
        contact += weight[:, u][ref] * np.exp(
            -0.5 * ((displaced - start[:, u][ref]) / 0.90) ** 2
        )
    target = np.stack((full, near, inside, contact), axis=2)
    if not np.isfinite(target).all() or target.min() < 0 or target.max() > 1.0000001:
        raise ValueError("Invalid training values")
    return target


def statistics(x, groups, target):
    if (
        x.shape[:2] != target.shape[:2]
        or len(groups) != x.shape[1]
        or target.shape[2] != len(LABELS)
    ):
        raise ValueError("Non-matching atom targets")
    rows = fresco.centered(x)
    y = fresco.scale(target, floor=0.10).astype("f")
    width = x.shape[2]
    out = np.zeros((fresco.CLASSES, width, width + len(LABELS)), dtype="f")
    for group in np.unique(groups):
        mask = groups == group
        a = rows[:, mask].reshape(-1, width)
        v = y[:, mask].reshape(-1, len(LABELS))
        out[group, :, :width] = a.T @ a
        out[group, :, width:] = a.T @ v
    out /= len(x) * x.shape[1]
    if not np.isfinite(out).all():
        raise ValueError("Invalid moments")
    return out


def describe(job):
    kit, root, row, out = job
    t = packet(kit)
    i = row["id"]
    s = chemistry.prepare(*t.inputs(i))
    xyz = read_case(root / "rhythm", row)["xyz"]
    x, groups = fresco.measure(s, xyz)
    truth = np.asarray(t.targets.example(t.data, i).coordinates)
    target = local(s, xyz, truth)
    moments = statistics(x, groups, target)
    fp = numeric_save(out / (i + ".npz"), moments=moments)
    return dict(
        id=i,
        sha256=fp,
        pool_sha256=row["sha256"],
        poses=len(xyz),
        atoms=x.shape[1],
        positives=int(target[:, :, 2].sum()),
    )


def code():
    cpp = Path(fresco._grotto.__file__).with_name("grotto.cpp")
    return dict(
        source=sha(__file__),
        native=sha(cpp),
        method=sha(fresco.__file__),
        labels=LABELS,
        names=fresco._grotto.names(),
    )


def build(kit, root, out, workers):
    with Training(kit) as t:
        rows, meta, _ = rhythm.verified(t, root)
        out.mkdir(exist_ok=False)
        entries = run_jobs([(kit, root, r, out) for r in rows], describe, out, workers)
        if [v["id"] for v in entries] != t.ids:
            raise ValueError("Incomplete atom observations")
        write(
            out / "manifest.json",
            dict(
                data=t.provenance(),
                pool=digest(meta),
                training_only=True,
                code=code(),
                jobs_sha256=digest(entries),
            ),
        )
        print(
            "Observations",
            sum(r["atoms"] * r["poses"] for r in entries),
            "inside",
            sum(r["positives"] for r in entries),
            flush=True,
        )


def verified(t, root):
    rows, meta, _ = rhythm.verified(t, root)
    stamp, entries = checked_table(root / "tiles", t, meta, rows)
    if stamp["code"] != code() or not stamp["training_only"]:
        raise ValueError("Wrong learning objective")
    return rows, entries, stamp


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=12)
    build(**vars(p.parse_args()))
