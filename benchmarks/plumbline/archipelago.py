"""Check the benefit of fresh conformers and repeated searches on external cases."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger
from rdkit.Chem import rdMolDescriptors

from benchmarks.cpu.frontier.generate_sieve import label_rmsd
from docking.plumbline.archipelago import Plan, count, elect, recover, seeds, stop
from docking.plumbline.engine import BINARY
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from .backstay import request, reference, signature
from .generate import ROSTER, roster
from .validate import metric

METHODS = (
    "original",
    "second",
    "third",
    "two",
    "three",
    "recurrent",
    "adaptive",
    "one_pool",
    "three_pool",
    "one_finalists",
    "three_finalists",
)


def predict(case, energy, force, plan):
    """Finish all decisions, including the early exit, before looking up a label."""
    populations, winners, raw = [], [], []
    out, work, times = {}, {}, []
    for label, seed in zip(
        ("original", "second", "third"), seeds(17, plan), strict=True
    ):
        started = perf_counter()
        island, best, pool = recover(case, energy, force, seed)
        populations.append(island)
        winners.append(best)
        raw.append(pool)
        out[label] = best[None]
        election = elect(case.graph, populations)
        result = election.first(case.graph)[None]
        if len(populations) == 1:
            if not np.allclose(result, out[label], atol=1e-8, rtol=0):
                raise AssertionError("One-search control changed")
            work["confidence"] = election.confidence()
        else:
            out["two" if len(populations) == 2 else "three"] = result
        if "adaptive" not in out and stop(case.graph, winners, election, plan):
            out["adaptive"] = result
            work["adaptive_rounds"] = len(populations)
        times.append(perf_counter() - started)
    out["recurrent"] = elect(case.graph, populations, recurrence=True).first(
        case.graph
    )[None]
    out["one_pool"], out["three_pool"] = raw[0], np.concatenate(raw)
    out["one_finalists"] = populations[0].initial
    out["three_finalists"] = np.concatenate([p.initial for p in populations])
    if set(out) != set(METHODS):
        raise AssertionError("Incomplete comparison")
    work["seconds"] = times
    work["poses"] = [a.candidates for a in populations]
    return out, work


def check(row, *, root, corpus, energy, force, plan):
    if row["split"] != "valid":
        raise ValueError("Only validation examples may be evaluated")
    stats = {}
    try:
        case, original = request(row, corpus, root)
        stats["rotors"] = rdMolDescriptors.CalcNumRotatableBonds(case.graph)
        poses, work = predict(case, energy, force, plan)
        stats.update(work)
    except (OSError, RuntimeError, ValueError) as e:
        return row, None, stats, str(e)
    ref = reference(row, original, corpus)
    geometry = {
        label: float(label_rmsd(x, ref, original).min()) for label, x in poses.items()
    }
    return row, geometry, stats, None


def validate(args):
    if args.offset < 0 or args.count <= 0 or args.workers <= 0:
        raise ValueError("Invalid comparison size")
    energy = Score.load(args.energy)
    force = Leeway.load(args.force)
    plan = Plan()
    total = count(energy, force, plan)
    rows = [r for r in roster()[args.offset :] if r["split"] == "valid"][: args.count]
    if len(rows) != args.count:
        raise ValueError("Insufficient validation cases")
    (args.root / "ligands").mkdir(exist_ok=True, parents=True)
    run = partial(
        check, root=args.root, corpus=args.corpus, energy=energy, force=force, plan=plan
    )
    results, stats = [], []
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as executor:
        for i, (row, scores, status, error) in enumerate(executor.map(run, rows), 1):
            if error:
                print("miss", row["pair"], error, flush=True)
            results.append([row, scores])
            stats.append(status)
            if i <= 3 or i == len(rows) or i % 50 == 0:
                print(i, round(perf_counter() - start, 1), flush=True)
    report = dict(
        rows=results,
        stats=stats,
        geometry=metric(results, METHODS),
        parameters=total,
        plan=vars(plan),
        seeds=seeds(17, plan),
        offset=args.offset,
        energy=signature(args.energy),
        force=signature(args.force),
        binary=signature(BINARY),
        roster=ROSTER,
    )
    with args.output.open("x") as file:
        json.dump(report, file, allow_nan=False)
    data = report["geometry"]["all"]
    if data["missing"] > 0.01 * len(rows):
        raise ValueError("Too many missing predictions")
    for key in METHODS:
        print(key, data["scores"][key]["correct"])


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "corpus", "energy", "force", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--offset", type=int, default=10000)
    parser.add_argument("--count", type=int, default=1600)
    parser.add_argument("--workers", type=int, default=1)
    validate(parser.parse_args())
