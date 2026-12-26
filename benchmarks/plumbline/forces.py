"""Fit rigid contact forces on external training poses, then measure held-out shifts."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.box.generate import target
from benchmarks.box.graph_data import matched_errors, symmetries
from benchmarks.box.plan import random_key
from benchmarks.cpu.frontier.generate_sieve import label_rmsd
from docking.plumbline.basins import Basins
from docking.plumbline.leeway import NAMES, Leeway, field, rigid_features
from docking.plumbline.model import CAP, Score
from docking.plumbline.rank import BASIN
from docking.refine import physics, shearwater
from docking.refine.rigid import _twist
from docking.refine.rigid._native import library
from .extend import read_graph, specification
from .generate import ROSTER, roster
from .validate import metric, read


def examples(key, rmsd, native):
    """Balance best examples with plausible near misses from native search."""
    good = np.flatnonzero(rmsd <= 3.3)
    if len(good) < 10:
        return good
    first = good[np.argsort(native[good], kind="stable")[:4]]
    closest = good[np.argsort(rmsd[good], kind="stable")[:2]]
    heads = np.unique(np.r_[first, closest])
    rest = np.setdiff1d(good, heads, assume_unique=True)
    draw = np.random.default_rng(random_key("leeway/" + key)).choice(
        rest, 10 - len(heads), replace=False
    )
    return np.r_[heads, draw]


def inputs(root, corpus, key, pool, ids):
    query, donor = key.split("__")
    ligand = root / "ligands" / (query + ".cif")
    graph = read_graph(corpus / query / "ligand.cif")
    xyz = pool["poses_A"][ids].astype(float)
    ref = target(corpus, query, donor, graph, np.array([a.GetAtomicNum() for a in graph.GetAtoms()]))
    encoded = physics.encode(
        corpus / donor / "receptor.cif", ligand, pool["ccd_names"], xyz, native=library()
    )
    if not np.allclose(label_rmsd(xyz, ref, graph), pool["rmsd"][ids], atol=1.0e-4):
        raise ValueError("Training alignment changed")
    return graph, encoded, ref


def projected_forces(graph, xyz, vectors):
    """Fit directly in Cartesian Å with the same damped joints as inference.

    Each column is the displacement from a unit coefficient. The Jacobian
    includes translations, rotations and acyclic torsions. No per-atom
    parameters are retained after fitting the global contact field.
    """
    axes = shearwater.joints(graph)
    j = shearwater.frame(xyz, axes)
    jt = j.transpose(0, 2, 1)
    ridge = np.full(j.shape[2], 10.0)
    ridge[:3] = 0.04
    ridge[3:6] = 0.40
    v = vectors.reshape(len(xyz), -1, len(NAMES))
    return j @ np.linalg.solve(jt @ j + np.diag(ridge), jt @ v)


def sample(row, *, root, corpus, projection="rigid"):
    if row["split"] != "train":
        raise ValueError("Only training examples enter the force fit")
    key = row["pair"]
    path = root / "pools" / (key + ".npz")
    if not path.exists():
        return None
    with np.load(path) as p:
        if str(p["pair"]) != key:
            raise ValueError("Mismatched training example")
        ids = examples(key, p["rmsd"], p["native_energy"])
        if not len(ids):
            return None
        graph, encoded, ref = inputs(root, corpus, key, p, ids)
        vectors = field(encoded, p["box"][0])
    xyz = encoded.ligand[..., :3]
    perms = symmetries(corpus, key.split("__")[0])
    _, residual = matched_errors(xyz, ref, perms, vectors=True)
    if projection == "flexible":
        graph = read_graph(root / "ligands" / (key.split("__")[0] + ".cif"))
        design = projected_forces(graph, xyz, vectors)
        a = np.column_stack([design.reshape(-1, len(NAMES)), residual.ravel()])
        return key, len(ids), a.T @ a / (len(ids) * xyz.shape[1])
    if projection != "rigid":
        raise ValueError("Unknown force projection")
    design = rigid_features(xyz, vectors)
    label = _twist.project(xyz, residual)
    # One average squared error per complex, including all six rigid components.
    a = np.column_stack([design.reshape(-1, len(NAMES)), label.ravel()])
    return key, len(ids), a.T @ a / len(ids)


def fit(args, rows, workers):
    operation = partial(sample, root=args.root, corpus=args.corpus, projection=args.projection)
    sums = np.zeros((len(NAMES) + 1, len(NAMES) + 1))
    keys, poses = [], 0
    start = perf_counter()
    train = [r for r in rows if r["split"] == "train"]
    for i, result in enumerate(workers.map(operation, train, chunksize=6), 1):
        if result is not None:
            k, n, values = result
            sums += values
            keys.append(k)
            poses += n
        if i % 500 == 0 or i == len(train):
            print("Fit", i, len(keys), poses, round(perf_counter() - start, 2), flush=True)
    if not keys or not np.isfinite(sums).all() or args.ridge <= 0:
        raise ValueError("Invalid training statistics")
    gram = sums[:-1, :-1] / len(keys)
    penalty = args.ridge * np.maximum(0.0025, np.diag(gram))
    force = np.linalg.solve(gram + np.diag(penalty), sums[:-1, -1] / len(keys))
    model = Leeway(dict(zip(NAMES, force.tolist(), strict=True)))
    model.save(args.output / "force.json")
    report = dict(
        parameters=len(NAMES),
        projection=args.projection,
        ridge=args.ridge,
        roster=ROSTER,
        limit=args.limit,
        train=len(keys),
        poses=poses,
        skipped=len(train) - len(keys),
        selection=sha256("\n".join(keys).encode()).hexdigest(),
    )
    (args.output / "force.run.json").write_text(json.dumps(report, indent=2) + "\n")
    return model


FACTORS = dict(base=0.0, half=0.5, one=1.0, long=1.5)


def validate(row, *, root, corpus, spec, ranker, force):
    if row["split"] != "valid":
        raise ValueError("Force test requires external validation examples")
    data = read(root, row, spec)
    if data is None:
        return row, None
    key = row["pair"]
    terms, _, _ = data
    scores = ranker(terms)
    with np.load(root / "pools" / (key + ".npz")) as pool:
        ligand = root / "ligands" / (key.split("__")[0] + ".cif")
        group = Basins(pool["poses_A"], scores, limit=BASIN.limit, graph=read_graph(ligand))
        selected = int(group.free_energy(BASIN).argmax())
        graph, encoded, reference = inputs(root, corpus, key, pool, [selected])
        center = pool["box"][0]
    xyz = encoded.ligand[..., :3]
    move = rigid_features(xyz, field(encoded, center)) @ np.array([force.weights[k] for k in NAMES])
    candidates = np.vstack([_twist.move(xyz, move, factor=f) for f in FACTORS.values()])
    distances = label_rmsd(candidates, reference, graph)
    return row, dict(zip(FACTORS, distances.tolist(), strict=True))


def run(args):
    rows = roster()[: args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    RDLogger.DisableLog("rdApp.*")
    with ProcessPoolExecutor(args.workers) as pool:
        force = Leeway.load(args.reuse) if args.reuse else fit(args, rows, pool)
        if not args.ranker:
            return
        model = Score.load(args.ranker)
        if len(model.weights) + len(NAMES) + len(vars(BASIN)) > CAP:
            raise ValueError("Combined score too large")
        spec = specification(args.root, tuple(args.add))
        job = partial(validate, root=args.root, corpus=args.corpus, spec=spec, ranker=model, force=force)
        validation = [r for r in rows if r["split"] == "valid"]
        records = list(pool.map(job, validation, chunksize=4))
    summary = metric(records, FACTORS)
    for key in FACTORS:
        print(
            key,
            *(summary[g]["scores"][key]["correct"] for g in summary),
            summary["all"]["scores"][key]["per_protein"],
        )
    (args.output / "motion.json").write_text(
        json.dumps(
            dict(
                geometry=summary,
                rows=records,
                factors=FACTORS,
                ranker=sha256(args.ranker.read_bytes()).hexdigest(),
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--ranker", type=Path)
    p.add_argument("--add", nargs="+", default=[])
    p.add_argument("--ridge", type=float, default=0.05)
    p.add_argument("--projection", choices=("rigid", "flexible"), default="rigid")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
