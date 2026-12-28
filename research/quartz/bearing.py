"""After prediction, distinguish misplacement from a wrong internal conformation.

The diagnostic uses the training target. It never supplies input coordinates,
weights or scores to a docking method. Its distances are geometric tests, not
physically checked successes. Reflections are forbidden.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import multiprocessing

import numpy as np

from research.tributary.kit import Training, digest, load, sha, write


def residual(xyz, truth, orders):
    """Best centered and rigid superpositions, including chemical symmetry."""
    x = np.asarray(xyz, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != t.shape or t.shape[1] != 3 or len(orders) < 1:
        raise ValueError("Expected a set of conformations and atom correspondences")
    y = t - t.mean(0)
    u = x - x.mean(axis=1, keepdims=True)
    base = (u * u).sum(axis=(1, 2)) + (y * y).sum()
    centered = np.full(len(x), np.inf)
    rigid = np.full(len(x), np.inf)
    for order in orders:
        # The diagonal trace gives the best translation alone. Proper rotations
        # cannot flip the handedness, even when a mirror would align better.
        xty = u.transpose(0, 2, 1) @ y[np.asarray(order, dtype=int)]
        diag = np.trace(xty, axis1=1, axis2=2)
        singular = np.linalg.svd(xty, compute_uv=False)
        trace = (
            singular[:, 0]
            + singular[:, 1]
            + np.where(np.linalg.det(xty) < 0, -singular[:, 2], singular[:, 2])
        )
        centered = np.minimum(centered, base - 2 * diag)
        rigid = np.minimum(rigid, base - 2 * trace)
    distances = np.sqrt(np.maximum(0.0, np.stack([centered, rigid]) / len(t)))
    if np.any(distances[1] > distances[0] + 1.0e-6) or not np.isfinite(distances).all():
        raise ValueError("Invalid registration")
    return distances


def diagnose(job):
    from research.tributary.sample import packet, read_case
    from docking.tributary import chemistry

    kit, root, row, saved, has_candidate = job
    key = row["id"]
    t = packet(kit)
    inputs = t.inputs(key)
    system = chemistry.prepare(*inputs)
    _, truth = t.targets.map_coordinates(inputs[1], t.data.read(key, "truth.sdf"))
    xyz = read_case(root / "paired-ring", row)["xyz"]
    if xyz.shape != (1, len(truth), 3):
        raise ValueError("Expected one predicted pose")
    raw = system.ligand[:, :3]
    center, fit = residual(np.concatenate([xyz, raw[None]]), truth, system.symmetry)
    center_error = np.linalg.norm(xyz[0].mean(0) - np.mean(truth, axis=0))
    if saved["hit"]:
        status = "hit"
    elif saved["geometry"]:
        status = "invalid_near"
    elif center[0] <= 2.0:
        status = "translation"
    elif fit[0] <= 2.0:
        status = "rotation"
    else:
        status = "internal"
    return dict(
        id=key,
        category=status,
        centroid=float(center_error),
        centered=float(center[0]),
        rigid=float(fit[0]),
        input_rigid=float(fit[1]),
        hinges=len(system.hinges),
        automorphisms=len(system.symmetry),
        available=has_candidate,
    )


def run(kit, root, out, workers):
    from .ledger import baseline
    from research.tributary.sample import read_jobs
    from . import funnel

    with Training(kit) as t:
        rows, h = baseline(t, root)
        doc = load(root / "funnel.json")
        previous = load(root / "funnel.private.json")
        if (
            doc["data"] != t.provenance()
            or doc["score_hash"] != digest(previous)
            or doc["source"] != sha(funnel.__file__)
        ):
            raise ValueError("Unknown candidate labels")
        jobs = []
        for r, a in zip(read_jobs(root / "paired-ring"), rows, strict=True):
            if r["id"] != a["id"]:
                raise ValueError("Wrong ranking order")
            good = any(v["hit"] for v in previous[r["id"]].values())
            jobs.append((kit, root, r, a["evaluations"]["wick"], good))
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as ex:
            records = list(ex.map(diagnose, jobs, chunksize=10))
        if [r["id"] for r in records] != t.ids:
            raise ValueError("Missing registration results")

        def stats(items):
            missed = [r for r in items if r["category"] != "hit"]
            return dict(
                cases=len(items),
                correct=counts(items, "hit"),
                failures=dict(Counter(r["category"] for r in missed)),
                sampled=dict(Counter(r["category"] for r in missed if r["available"])),
                initial_2=sum(r["input_rigid"] <= 2.0 for r in items),
                initial_1=sum(r["input_rigid"] <= 1.0 for r in items),
                predicted_2=sum(r["rigid"] <= 2.0 for r in items),
                predicted_1=sum(r["rigid"] <= 1.0 for r in items),
                centroid_over_2=sum(r["centroid"] > 2.0 for r in missed),
                mappings_at_cap=sum(r["automorphisms"] == 256 for r in items),
            )

        def counts(items, what):
            return sum(r["category"] == what for r in items)

        sums = {}
        for task in ("cross", "redock"):
            group = [r for r in records if t.data.rows[r["id"]]["task"] == task]
            bins = {"all": stats(group)}
            for low, high in ((0, 3), (4, 7), (8, 160)):
                bins[f"{low}-{high}"] = stats(
                    [r for r in group if low <= r["hinges"] <= high]
                )
            print(task, bins["all"])
            sums[task] = bins
        write(out.with_suffix(".private.json"), records)
        write(
            out,
            dict(
                role="training_label_diagnostic",
                data=t.provenance(),
                source=sha(__file__),
                baseline=digest(h),
                funnel=digest(doc),
                aggregate=sums,
                records=digest(records),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=6)
    run(**vars(p.parse_args()))
