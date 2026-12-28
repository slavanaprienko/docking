"""Gimbal. Train the same score against decoys with similar placement or shape.

All quantities involving the observed ligand are training targets. Inference
is identical to Jade apart from the values of the 373 energy coefficients.
No fitted ranker is used to select fitting examples.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

from docking.rapids import cairn
from docking.tributary import chemistry
from research.rapids import current, loom
from research.tributary import flint, training
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet, read_case, validate_store
from . import bearing


def distances(xyz, target, sym):
    """Align only atom names here. Do not rotate the ligand for contact metrics."""
    a = np.array(xyz, copy=True)
    best = np.square(xyz - target).sum((1, 2))
    for order in sym:
        b = xyz[:, order, :]
        d = np.square(b - target).sum((1, 2))
        take = d < best
        a[take] = b[take]
        best[take] = d[take]
    return a


def soft_contact(distance):
    return np.exp(-0.5 * (np.maximum(distance - 3.5, 0.0) / 1.25) ** 2)


def labels(positions, target, protein, sym):
    n, k = positions.shape[:2]
    flat = positions.reshape(-1, 3)
    # A ligand can occupy the right volume with its chemical groups reversed.
    # Symmetric shape similarity ignores identity deliberately.
    q = cdist(flat, target, "sqeuclidean").reshape(n, k, k)
    overlap = 0.5 * (
        np.exp(-0.5 * q.min(1) / 1.4**2).mean(1)
        + np.exp(-0.5 * q.min(2) / 1.4**2).mean(1)
    )
    center = np.linalg.norm(positions.mean(1) - target.mean(0), axis=1)
    _, internal = bearing.residual(positions, target, sym)
    centered = np.exp(-0.5 * ((center / 1.6) ** 2 + (internal / 1.6) ** 2))
    mapped = distances(positions, target, sym)
    correct = np.exp(-0.5 * ((mapped - target) ** 2).sum(2) / 1.4**2).mean(1)
    # Recover the distribution of contacts with protein atoms that actually
    # line the observed site. True positions are used only on the fitting side.
    near = cdist(target, protein)
    include = near.min(0) < 6.5
    if np.any(include):
        key = soft_contact(near[:, include])
        placed = soft_contact(cdist(mapped.reshape(-1, 3), protein[include])).reshape(
            n, -1
        )
        overlap_contact = (
            2.0
            * (placed @ key.ravel())
            / (np.sum(key**2) + np.sum(placed**2, axis=1) + 1.0e-9)
        )
    else:
        overlap_contact = np.zeros(n)
    return np.stack((overlap, centered, correct, overlap_contact), axis=1).astype("f")


def build(job):
    kit, root, row = job
    t = packet(kit)
    key = row["id"]
    coords = read_case(root / "reach", row)["xyz"]
    inputs = t.inputs(key)
    _, truth = t.targets.map_coordinates(inputs[1], t.data.read(key, "truth.sdf"))
    sys = chemistry.prepare(*inputs)
    data = labels(coords, np.asarray(truth), sys.protein[:, :3], sys.symmetry)
    if data.shape != (row["poses"], 4) or not np.isfinite(data).all():
        raise ValueError("Inconsistent orientation supervision")
    return key, data


def preference(row, x, values, style):
    y = training.target(row.measured)
    overlap, centered, matched, contacts = values.T
    if style == "labels":
        mix = np.stack((y, contacts, matched, matched - 0.5 * overlap), axis=1)
        return current.preference(row, x, row.measured, ys=mix)
    if style == "shape":
        w = 0.025 + overlap**4
    elif style == "frame":
        w = 0.025 + centered**2
    else:
        raise ValueError("Unknown contrast")
    # A pair gets weight w_i * w_j. This favors disagreements between
    # candidates with near-native shape or frame, without changing inference.
    w = w.astype("d")
    w /= w.sum()
    t = y - w @ y
    z = t / max(0.075, np.sqrt(w @ (t * t)))
    a = x - w.astype("f") @ x
    scale = np.sqrt(row.weight)
    quality = min(1.0, np.exp(0.43 * (2.5 - row.y.min()))) ** 2
    return a, z[:, None], w * scale * quality, scale


def fits(t, rows, targets):
    data = {i: cairn.reduce_pairs(row.x) for i, row in rows.items()}

    def equations(style):
        def example(i):
            return preference(rows[i], data[i], targets[i], style)

        return current.fold_equations(t, example, 373)

    shared = equations("labels")
    results = {}
    for k, (g, b) in shared.items():

        def solve(target):
            return flint.solve_score((g, target), 0.03)

        results[k] = {
            "jade": solve(b[:, 0]),
            "contact": solve(0.5 * (b[:, 0] + b[:, 1])),
            "mapped": solve(0.5 * (b[:, 0] + b[:, 2])),
            "exchange": solve(0.5 * (b[:, 0] + b[:, 3])),
        }
    for style in ("shape", "frame"):
        conditioned = equations(style)
        for k, (q, z) in conditioned.items():
            g, b = shared[k]
            results[k][style] = flint.solve_score(
                (0.5 * (g + q), 0.5 * (b[:, 0] + z[:, 0])), 0.03
            )
    return results


def fit(kit, root, out, workers):
    with Training(kit) as t:
        s, cases = validate_store(root / "reach", t)
        if s["fitted"]:
            raise ValueError("Target creation needs an unfitted search")
        jobs = [(kit, root, r) for r in cases]
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as ex:
            values = {}
            for j, (key, y) in enumerate(ex.map(build, jobs, chunksize=6), 1):
                values[key] = y
                if j % 500 == 0:
                    print(j, len(t.ids), "training labels", flush=True)
        if list(values) != t.ids:
            raise ValueError("Incomplete orientation training data")
        rows, meta = loom.data(t, root / "reach", False)
        if meta["pool"] != digest(s):
            raise ValueError("Inconsistent training source")
        models = fits(t, rows, values)
        weights = {}
        for k, (train, check) in enumerate(t.folds, 1):
            weights[str(k)] = dict(
                fit=digest(train),
                check=digest(check),
                models={name: beta.tolist() for name, beta in models[k].items()},
            )
        write(
            out,
            dict(
                data=t.provenance(),
                pool=meta,
                source=sha(__file__),
                bearing=sha(bearing.__file__),
                models=weights,
                sha256=digest(weights),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=10)
    fit(**vars(p.parse_args()))
