"""Local displacement supervision from independent training search archives.

Fit the motion attainable by translations, rotations and acyclic torsions.
We compute spatial features on the entire unlabelled shortlist before selecting
examples with known errors for this supervised local optimization problem.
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

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import helm, shearwater as S, precision as P
from docking.refine.rigid._models import load
from .generate import LIBRARY, WEIGHTS
from .graph_data import symmetries
from .learn import roster
from .plan import random_key


def attainable(jacobian, stiffness=5.0):
    """Return L^-1 J^T, so B^T B projects onto regularized local motions."""
    jt = jacobian.transpose(0, 2, 1)
    damp = np.full(jt.shape[1], stiffness)
    damp[:3], damp[3:6] = 0.04, 0.40
    lower = np.linalg.cholesky(jt @ jacobian + np.diag(damp))
    return np.linalg.solve(lower, jt)


def displacement(xyz, reference, permutations):
    closest = np.full(len(xyz), np.inf)
    target = np.zeros_like(xyz)
    for p in permutations:
        delta = reference[p] - xyz
        squared = np.square(delta).sum(-1).mean(-1)
        better = squared < closest
        target[better] = delta[better]
        closest = np.minimum(closest, squared)
    return target, np.sqrt(closest)


def select(labels, key, count=6):
    near = np.flatnonzero(labels <= 4.6)
    if len(near) <= count:
        return near
    order = near[np.argsort(labels[near])]
    rng = np.random.default_rng(random_key("helm-" + key))
    closest = order[:2]
    weights = np.exp(-0.5 * np.square((labels[order[2:]] - 2.1) / 0.96))
    rest = rng.choice(order[2:], count - 2, p=weights / weights.sum(), replace=False)
    return np.r_[closest, rest]


def build(row, *, root, out):
    key = row["pair"]
    q, d = key.split("__")
    dest = out / row["split"] / (key + ".npz")
    if dest.exists():
        return "reused", 0
    ligand = root / "ligands" / (q + ".cif")
    rec = root / "corpus" / d / "receptor.cif"
    with np.load(root / "decoys" / row["split"] / (key + ".npz")) as data:
        if key != str(data["pair"]) or str(data["family"]) != row["family"]:
            raise ValueError("Mismatched query")
        labels = data["label"][:24]
        if labels.min() > 4.6:
            return "far", 0
        xyz = data["xyz"][:24].astype(float)
        reference = data["reference"]
        center = data["box"][0]
        env = data["atom"][:24].astype(np.float32)
    mol = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
    names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
    models = load(WEIGHTS / "refinement" / "rigid")
    native = P.library(LIBRARY)
    _, _, _, field, local, vectors = S.directions(native, rec, ligand, names, xyz, models)
    scalar, tensor = helm.features(xyz, field, local, vectors, env, center)
    idx = select(labels, key)
    structure = S.joints(mol)
    if len(structure.a) > 48:
        return "large", 0
    jacobian = S.frame(xyz[idx], structure)
    mapping = attainable(jacobian)
    y, rmsd = displacement(xyz[idx], reference, symmetries(root / "corpus", q))
    if not np.allclose(labels[idx], rmsd, atol=1.0e-4):
        raise ValueError("Displacement reference differs from symmetry label")
    tmp = dest.with_suffix(".pending.npz")
    np.savez_compressed(
        tmp,
        version=helm.VERSION,
        key=key,
        scalar=scalar[idx].astype(np.float16),
        vector=tensor[idx].astype(np.float16),
        field=field[idx].astype(np.float16),
        map=mapping.astype(np.float16),
        target=y.astype(np.float32),
        rmsd=rmsd,
    )
    tmp.replace(dest)
    return "ok", len(idx)


def run(args):
    groups, _ = roster(args.root, args.upto)
    rows = []
    for name in ("train", "valid"):
        rows.extend(groups[name])
        (args.output / name).mkdir(exist_ok=True, parents=True)
    fn = partial(build, root=args.root, out=args.output)
    start = monotonic()
    poses, counts = 0, Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (label, n) in enumerate(pool.map(fn, rows, chunksize=4), 1):
            counts[label] += 1
            poses += n
            if i in (4, 100, len(rows)) or i % 500 == 0:
                print(i, poses, dict(counts), round(monotonic() - start, 1), flush=True)
    report = dict(version=helm.VERSION, counts=counts, poses=poses, groups=len(rows))
    (args.output / "study.json").write_text(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--upto", type=int)
    p.add_argument("--workers", type=int, default=4)
    run(p.parse_args())
