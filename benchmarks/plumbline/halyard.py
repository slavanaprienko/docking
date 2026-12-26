"""Measure angular and rigid correction choices on a fixed external validation split."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.cpu.frontier.generate_sieve import label_rmsd
from docking.plumbline.basins import Basins, Rule
from docking.plumbline.halyard import advance
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import BASIN, parameter_count

from .extend import read_graph, specification
from .forces import inputs
from .generate import roster
from .validate import read, metric

CHOICES = {"equal": BASIN, "mode": Rule(fraction=0.85)}
MOVES = ("base", "rigid1", "rigid2", "rigid3", "bend1", "bend2", "bend3")


def rank(row, *, root, corpus, spec, energy, force):
    data = read(root, row, spec)
    if data is None:
        return row, None
    terms, _, _ = data
    key = row["pair"]
    graph = read_graph(root / "ligands" / (key.split("__")[0] + ".cif"))
    with np.load(root / "pools" / (key + ".npz")) as pool:
        context = Basins(pool["poses_A"], energy(terms), limit=BASIN.limit, graph=graph)
        chosen = [int(context.free_energy(rule).argmax()) for rule in CHOICES.values()]
        ids, inverse = np.unique(chosen, return_inverse=True)
        original, atoms, reference = inputs(root, corpus, key, pool, ids)
        center = pool["box"][0]
    coordinates = [atoms.ligand[..., :3]]
    for flexible in (False, True):
        for n in (1, 2, 3):
            coordinates.append(advance(graph, atoms, center, force, flexible=flexible, steps=n))
    distances = label_rmsd(np.concatenate(coordinates), reference, original).reshape(len(MOVES), -1)
    d = {
        f"{name}/{move}": float(distances[j, index])
        for name, index in zip(CHOICES, inverse, strict=True)
        for j, move in enumerate(MOVES)
    }
    return row, d


def main(args):
    energy = Score.load(args.model)
    force = Leeway.load(args.force)
    parameter_count(energy, basin=True, force=force)
    cfg = json.loads(args.model.with_suffix(".run.json").read_bytes())
    spec = specification(args.root, tuple(cfg.get("additions", [])))
    job = partial(rank, root=args.root, corpus=args.corpus, spec=spec, energy=energy, force=force)
    rows = [r for r in roster()[: args.limit] if r["split"] == "valid"]
    records = []
    RDLogger.DisableLog("rdApp.*")
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(job, rows, chunksize=4), 1):
            records.append(record)
            if i % 250 == 0 or i == len(rows):
                print(i, round(perf_counter() - start, 1), flush=True)
    names = [f"{name}/{move}" for name in CHOICES for move in MOVES]
    summary = metric(records, names)
    for name in names:
        print(
            name,
            *(g["scores"][name]["correct"] for g in summary.values()),
            summary["all"]["scores"][name]["per_protein"],
        )
    args.output.write_text(
        json.dumps(
            dict(
                geometry=summary,
                rows=records,
                energy=sha256(args.model.read_bytes()).hexdigest(),
                force=sha256(args.force.read_bytes()).hexdigest(),
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("force", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=1)
    main(p.parse_args())
