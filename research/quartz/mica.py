"""Mica. An energy contributed by each ligand atom, fitted to local accuracy.

The target is the closeness of the mapped ligand atom, optionally discounted
when the remainder of the ligand is wrong. No atom identity or reference
coordinates are available to the pose score. Each fit sees only its training
rows. We share 60 coefficients and fit 40 corrections per chemical class.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np

from docking.rapids import cairn
from docking.tributary import chemistry
from research.rapids import current, grotto
from research.tributary.flint import solve_score
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet, read_case, validate_store
from research.tributary.training import checked_table
from . import pools

# Corrections for 16 physical channels and 24 radial channels per ligand class.
LOCAL = (0, 5, 6, 7, 11, 14, 16, 17, 18, 23, 27, 35, 38, 40, 46, 57)
WIDTH = 60 + 6 * 40
LABELS = ("atom", "context")
RIDGE = 0.01


def channels(a):
    if a.ndim != 3 or a.shape[2] != 104 or not np.isfinite(a).all():
        raise ValueError("Unexpected site channels")
    pairs = a[..., 60:].reshape(*a.shape[:2], 11, 4)
    mapping = np.eye(6, dtype="f")[cairn.PRO_GROUP].T
    radial = (mapping @ pairs).reshape(*a.shape[:2], 24)
    return np.concatenate((a[..., :60], a[..., LOCAL], radial), axis=2)


def columns(k):
    return np.r_[:60, 60 + k * 40 : 100 + k * 40]


def atom_targets(xyz, target, symmetry):
    """Match a single legal permutation of the crystal ligand to each pose."""
    best = ((xyz - target) ** 2).sum(2)
    for order in symmetry:
        dist = ((xyz - target[order]) ** 2).sum(2)
        keep = dist.sum(1) < best.sum(1)
        best[keep] = dist[keep]
    local = np.exp(-0.5 * best / 1.4**2)
    context = np.exp(-0.5 * best.mean(1, keepdims=True) / 2.25**2)
    return np.stack([local, local * context], axis=2).astype("f")


def accumulate(job):
    kit, root, folds, batch = job
    t = packet(kit)
    g = np.zeros((WIDTH, WIDTH))
    b = np.zeros((WIDTH, len(LABELS)))
    total, examples = 0.0, 0
    for s, a in batch:
        key = s["id"]
        system = chemistry.prepare(*t.inputs(key))
        positions = read_case(root / "reach", s)["xyz"]
        packet_a = read_case(root / "reach-atom", a)
        x = channels(packet_a["x"])
        _, y = t.targets.map_coordinates(
            t.data.read(key, "query.sdf"), t.data.read(key, "truth.sdf")
        )
        target = atom_targets(positions, np.asarray(y), system.symmetry)
        if (
            not np.array_equal(system.ligand[:, 3], packet_a["types"])
            or x.shape[:2] != target.shape[:2]
            or not np.isfinite(target).all()
        ):
            raise ValueError("Unaligned atom features")
        # Center on this atom in this input. Each complex gets one total weight.
        # Never derive a scaling statistic from another example.
        n = len(x) * x.shape[1]
        scale = np.sqrt(t.data.rows[key]["weight"])
        total += scale
        examples += n
        x -= x.mean(0)
        target -= target.mean(0)
        target /= np.maximum(0.075, np.sqrt((target**2).mean((0, 1))))
        group = cairn.LIG_GROUP[packet_a["types"]]
        for k in np.unique(group):
            p = x[:, group == k, :].reshape(-1, x.shape[2])
            z = target[:, group == k, :].reshape(-1, len(LABELS))
            idx = columns(k)
            g[np.ix_(idx, idx)] += (p.T @ p) * (scale / n)
            b[idx] += (p.T @ z) * (scale / n)
    return folds, g, b, total, examples, [s["id"] for s, _ in batch]


def roster(t, root, pool):
    raw, cases = validate_store(root / pool, t)
    ref = load(Path(__file__).parents[1] / "rapids/evidence/selection.json")
    expected = ref["coordinates"][pools.POOLS.index(pool)]
    features, rows = checked_table(root / (pool + "-atom"), t, raw, cases)
    if (
        raw["fitted"]
        or digest([v["sha256"] for v in cases]) != expected
        or features["source"] != sha(grotto.__file__)
        or features["native"] != grotto.native()
        or features["names"] != grotto._grotto.names()
    ):
        raise ValueError("Mismatched training poses or channels")
    return cases, rows, digest(features)


def run(kit, root, out, workers):
    with Training(kit) as t:
        cases, rows, evidence = roster(t, root, "reach")
        by_fold = defaultdict(list)
        membership = current.partition(t)
        for pair in zip(cases, rows, strict=True):
            subset = membership[pair[0]["id"]]
            if subset:
                by_fold[subset].append(pair)
        jobs = [
            (kit, root, folds, group[i : i + 64])
            for folds, group in sorted(by_fold.items())
            for i in range(0, len(group), 64)
        ]
        stats = {
            k: [np.zeros((WIDTH, WIDTH)), np.zeros((WIDTH, len(LABELS))), 0.0, 0, []]
            for k in range(1, 6)
        }
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            for j, (folds, g, b, m, n, keys) in enumerate(
                executor.map(accumulate, jobs), 1
            ):
                for k in folds:
                    r = stats[k]
                    r[0] += g
                    r[1] += b
                    r[2] += m
                    r[3] += n
                    r[4].extend(keys)
                if j % 10 == 0:
                    print(j, "of", len(jobs), "batches", flush=True)
        fits = {}
        for k, (fit, check) in enumerate(t.folds, 1):
            g, b, m, n, keys = stats[k]
            if sorted(keys) != sorted(fit) or set(keys) & set(check) or m <= 0:
                raise ValueError("Mica fit outside its training partition")
            beta = solve_score((g / m, b / m), RIDGE)
            if not np.isfinite(beta).all():
                raise ValueError("Invalid coefficients")
            fits[str(k)] = dict(
                fit=digest(fit),
                check=digest(check),
                atoms=n,
                weights=dict(zip(LABELS, beta.T.tolist(), strict=True)),
            )
            print("Fold", k, "training atom positions", n)
        write(
            out,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                input=evidence,
                models=fits,
                sha256=digest(fits),
                ridge=RIDGE,
                count=WIDTH,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    run(**vars(parser.parse_args()))
