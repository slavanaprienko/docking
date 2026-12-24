"""Matched training examples for a receptor contact model.

Orient a *generated* ligand shape near the external training target and
make a second, erroneous placement of exactly the same shape. The network
cannot tell the two apart from isolated ligand geometry. This code only runs
on the training partition of the external corpus. No augmentation is used on
validation cases, benchmarks or production inputs.
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import monotonic

import gemmi
import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine.context import atom_features
from docking.refine import precision as P, sounder
from .generate import LIBRARY
from .graph_data import matched_errors, symmetries
from .learn import roster
from .plan import random_key, split

VERSION = "fulmar-pairs-1"


def align(xyz, reference, permutations):
    """The closest proper rotation of each shape, across complete symmetries."""
    x = xyz.astype(float) - xyz.astype(float).mean(1, keepdims=True)
    center = reference.mean(0)
    out = np.empty_like(x)
    best = np.full(len(x), np.inf)
    for p in permutations:
        y = reference[p] - center
        u, _, vt = np.linalg.svd(x.transpose(0, 2, 1) @ y)
        u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
        moved = x @ (u @ vt)
        error = np.square(moved - y).sum((1, 2))
        better = error < best
        best = np.minimum(error, best)
        out[better] = moved[better]
    return out + center, np.sqrt(best / x.shape[1])


def paired(xyz, reference, permutations, rng):
    """Five shape-matched pairs with progressively harder orientation errors."""
    aligned, rmsd = align(xyz, reference, permutations)
    indices = np.argsort(rmsd, kind="stable")
    ids = np.r_[
        indices[0], rng.choice(indices[1:12], 2, replace=False), rng.choice(indices[12:], 2, replace=False)
    ]
    x = aligned[ids]
    center = x.mean(1, keepdims=True)
    x = x - center
    scale = np.maximum(1.0, np.linalg.norm(x, axis=-1).mean(1))
    axes = rng.normal(size=(15, 3))
    axes /= np.maximum(1.0e-8, np.linalg.norm(axes, axis=1, keepdims=True))
    # Both arms use the same distribution of centroid translations. Charge,
    # stereochemistry, internal strain and atom naming are shared within pairs.
    target = np.array([0.13, 0.32, 0.50, 0.74, 0.92]) / scale
    rotation = Rotation.from_rotvec(axes[:5] * target[:, None]).as_matrix()
    shift = axes[5:10] * np.array([0.22, 0.48, 0.63, 0.85, 1.05])[:, None]
    close = x @ rotation + center + shift[:, None]
    # Include end-for-end flips about axes of inertia, along with partial turns.
    _, _, inertia = np.linalg.svd(x, full_matrices=False)
    directions = axes[10:].copy()
    directions[:2] = inertia[:2, -1]
    angle = np.r_[rng.uniform(2.85, np.pi, 2), rng.uniform(0.65, 2.3, 2), 2.7 / scale[-1]]
    turn = Rotation.from_rotvec(directions * angle[:, None]).as_matrix()
    flip = x @ turn + center + shift[:, None]
    # A rotation of a symmetric molecule may still be correct. Compute each
    # label from the final geometry, independently of the construction.
    return np.concatenate([close, flip])


def augment(row, *, root, output):
    q, donor = row["pair"].split("__")
    if row["split"] != "train" or split(row["family"]) != "train":
        raise ValueError("A training example is required")
    key = row["pair"]
    dest = output / (key + ".npz")
    if dest.exists():
        return "reused", 0, 0
    with np.load(root / "decoys/train" / (key + ".npz")) as z:
        if str(z["schema"]) != sounder.schema() or str(z["pair"]) != key or str(z["family"]) != row["family"]:
            raise ValueError("Mismatched search archive")
        xyz, ref = z["xyz"], z["reference"].astype(float)
        edges = z["edges"]
        before = bool((z["label"][:24] <= 2.0).any())
    rng = np.random.default_rng(random_key(VERSION + key))
    permutations = symmetries(root / "corpus", q)
    poses = paired(xyz, ref, permutations, rng)
    error = matched_errors(poses, ref, permutations)
    receptor = root / "corpus" / donor / "receptor.cif"
    ligand = root / "ligands" / (q + ".cif")
    query = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
    names = tuple(a.GetProp("ccd_name") for a in query.GetAtoms())
    atoms, bonds = atom_features(receptor, ligand, names, poses.astype(np.float32), native=P.library(LIBRARY))
    if not np.array_equal(bonds, edges):
        raise ValueError("Query graph differs across augmentations")
    label = np.sqrt(np.square(error).mean(1))
    tmp = dest.with_suffix(".pending.npz")
    np.savez_compressed(
        tmp, version=VERSION, key=key, atom=atoms.astype(np.float16), error=error, label=label
    )
    tmp.replace(dest)
    return "generated", int((label <= 2.0).sum()), int(not before and bool((label <= 2.0).any()))


def run(args):
    data, _ = roster(args.root, args.upto)
    rows = data["train"]
    start = monotonic()
    args.output.mkdir(exist_ok=True, parents=True)
    fn = partial(augment, root=args.root, output=args.output)
    statuses = Counter()
    positives = gains = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (state, pos, added) in enumerate(pool.map(fn, rows, chunksize=8), 1):
            statuses[state] += 1
            positives += pos
            gains += added
            if i in (8, 96, len(rows)) or i % 500 == 0:
                print(
                    i,
                    dict(statuses),
                    "positives",
                    positives,
                    "new",
                    gains,
                    "elapsed",
                    round(monotonic() - start, 1),
                    flush=True,
                )
    summary = dict(pairs=len(rows), version=VERSION, counts=dict(statuses), positives=positives, gains=gains)
    (args.output / "status.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--upto", type=int)
    run(p.parse_args())
