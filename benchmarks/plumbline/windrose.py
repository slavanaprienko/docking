"""Windrose compares searches on external validation pairs using one fixed energy."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.box.generate import train_box, target
from benchmarks.cpu.frontier.generate_sieve import independent_ligand, label_rmsd
from benchmarks.pose_ranking.archive import predict
from docking.refine import kestrel
from docking.plumbline.basins import Basins, Rule
from docking.plumbline.basis import Terms, deviation
from docking.plumbline.engine import Input, BINARY
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import evaluate, parameter_count, BASIN

from .generate import roster
from .extend import read_graph
from .validate import metric

# The second seed is repeated to isolate preparation and pocket search choices.
SEARCH = {
    "ordinary": (17, False, False),
    "repeat": (31, False, False),
    "contacts": (31, True, False),
    "rings": (31, True, True),
}
COMBINATIONS = {
    "twice": ("ordinary", "repeat"),
    "paired": ("ordinary", "contacts"),
    "mixed": ("ordinary", "rings"),
    "combined": tuple(SEARCH),
}
RULES = {"equal": BASIN, "mode": Rule(fraction=0.85)}


def generate(request, seed, contacts, rings, tmp):
    if rings:
        path = tmp / "shapes.cif"
        kestrel.append(request.ligand, path, seed=seed)
        request = replace(request, ligand=path)
    start = perf_counter()
    pool = predict(
        BINARY,
        request.receptor,
        request.ligand,
        request.center,
        request.size,
        threads=1,
        seed=seed,
        budget="full",
        pocket_triplets=contacts,
        fragment_beam=contacts,
    )
    if tuple(pool["ccd_names"]) != request.names or "ranked_indices" in pool:
        raise ValueError("Unexpected atom order or learned score")
    return pool, perf_counter() - start


def union(runs, names):
    terms = [runs[k][0] for k in names]
    energy = np.concatenate([runs[k][1]["native_energy"] for k in names]).astype(float)
    xyz = np.concatenate([runs[k][1]["poses_A"] for k in names])
    x = np.concatenate([t.matrix for t in terms])
    # An exact repeat counts once, even when several starts reach it.
    rows = np.sort(np.unique(xyz.reshape(len(xyz), -1), axis=0, return_index=True)[1])
    energy = energy[rows]
    x = x[rows]
    keys = terms[0].names
    if not all(t.names == keys for t in terms):
        raise ValueError("Incompatible search features")
    x[:, keys.index("native.log_gap")] = np.log1p(energy - energy.min())
    x[:, keys.index("native.relative")] = deviation(energy, 0.5)
    return Terms(keys, x), dict(poses_A=xyz[rows], native_energy=energy)


def trial(row, *, corpus, model, force):
    pair = row["pair"]
    query, donor = pair.split("__")
    try:
        if row["split"] != "valid":
            raise ValueError("Expected an external validation pair")
        with TemporaryDirectory() as d:
            tmp = Path(d)
            original = read_graph(corpus / query / "ligand.cif")
            ligand = independent_ligand(original, tmp, query)
            graph = read_graph(ligand)
            request = Input(
                corpus / donor / "receptor.cif",
                None,
                ligand,
                graph,
                *train_box(corpus, donor, pair, row["redock"]),
            )
            runs, cost = {}, {}
            for key, spec in SEARCH.items():
                start = perf_counter()
                archive, search_time = generate(request, *spec, tmp)
                terms = request.features(archive, model)
                runs[key] = (terms, archive)
                cost[key] = (len(terms.matrix), search_time, perf_counter() - start)
            predictions, pools = {}, {}
            for key in (*SEARCH, *COMBINATIONS):
                t, p = runs[key] if key in runs else union(runs, COMBINATIONS[key])
                xyz = p["poses_A"]
                score = evaluate(t, model, graph, p)
                neighborhood = Basins(xyz, score, graph=graph, limit=BASIN.limit)
                for label, rule in RULES.items():
                    idx = int(neighborhood.free_energy(rule).argmax())
                    predictions[key + "/" + label] = xyz[idx]
                pools[key] = xyz
            selected = np.stack(list(predictions.values()))
            refined = request.correct(selected, list(range(len(selected))), force)
            # No aligned query coordinates are read before all predictions are fixed.
            elements = np.array([a.GetAtomicNum() for a in original.GetAtoms()])
            reference = target(corpus, query, donor, original, elements)
            outcomes = {}
            for suffix, coords in (("", selected), ("/force", refined)):
                values = label_rmsd(coords, reference, original)
                outcomes.update({k + suffix: float(y) for k, y in zip(predictions, values, strict=True)})
            best = {k: float(label_rmsd(pools[k], reference, original).min()) for k in SEARCH}
            for k, keys in COMBINATIONS.items():
                best[k] = min(best[j] for j in keys)
            outcomes.update({k + "/pool": v for k, v in best.items()})
            return row, outcomes, cost
    except Exception as exc:
        return row, None, repr(exc)


def main(args):
    rows = [r for r in roster()[args.offset :] if r["split"] == "valid"][: args.count]
    if len(rows) != args.count or args.count < 1 or args.offset < 0:
        raise ValueError("Insufficient external validation rows")
    model = Score.load(args.model)
    force = Leeway.load(args.force)
    count = parameter_count(model, force=force, basin=True)
    RDLogger.DisableLog("rdApp.*")
    job = partial(trial, corpus=args.corpus, model=model, force=force)
    records, times = [], []
    start = perf_counter()
    with args.out.with_suffix(".jsonl").open("x") as log, ProcessPoolExecutor(args.workers) as pool:
        for i, (row, values, cost) in enumerate(pool.map(job, rows), 1):
            if values is None:
                print("error", row["pair"], cost, flush=True)
            records.append((row, values))
            times.append(cost)
            log.write(json.dumps((row, values, cost)) + "\n")
            if i <= 3 or i % 50 == 0 or i == len(rows):
                print(i, round(perf_counter() - start, 1), flush=True)
                log.flush()
            if i == 10 and not any(v for _, v in records):
                raise RuntimeError("Every initial search failed")
    methods = list(next(v for _, v in records if v))
    table = metric(records, methods)
    for key in methods:
        print(
            key,
            *(group["scores"][key]["correct"] for group in table.values()),
            table["all"]["scores"][key]["per_protein"],
        )
    args.out.write_text(
        json.dumps(
            dict(
                geometry=table,
                rows=records,
                times=times,
                offset=args.offset,
                parameters=count,
                model=sha256(args.model.read_bytes()).hexdigest(),
                force=sha256(args.force.read_bytes()).hexdigest(),
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("force", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--offset", type=int, default=10000)
    p.add_argument("--count", type=int, default=1600)
    p.add_argument("--workers", type=int, default=1)
    main(p.parse_args())
