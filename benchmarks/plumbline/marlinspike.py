"""Compare flexible proposals to a third search on external validation cases."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from rdkit import RDLogger
from rdkit.Chem import rdMolDescriptors

from benchmarks.cpu.frontier.generate_sieve import label_rmsd
from docking.plumbline.engine import BINARY, combine_pools
from docking.plumbline.leeway import Leeway
from docking.plumbline.marlinspike import propose, refine
from docking.plumbline.model import Score
from docking.plumbline.rank import adjust, parameter_count
from docking.plumbline.undertow import CURRENTS
from docking.refine import kestrel

from .backstay import SEARCH, reference, request, signature
from .generate import ROSTER, roster
from . import outrigger
from .validate import metric

METHODS = ("base", "third", "gimbal", "marlinspike", "combined")
MEASURES = ("first", "start", "nine", "available", "pool")


def choose(case, pool, energy, force, *, population=None):
    xyz, ids, scores, _ = adjust(
        case,
        pool,
        energy,
        force,
        modes=9,
        basin="mode",
        steps=2,
        flexible=True,
        drift=True,
        population=population,
    )
    return scores, {
        "first": xyz[ids[:1]],
        "start": pool["poses_A"][ids[:1]],
        "nine": xyz[ids],
        "available": pool["poses_A"][np.argsort(-scores, kind="stable")[:128]],
        "pool": pool["poses_A"],
    }


def predict(case, energy, force, *, trial=False):
    """The donor here is another pose of this query in the same receptor."""
    base = case.search(**SEARCH)
    scores, first = choose(case, base, energy, force)
    out = {"base": first}
    counts = {"base": len(base["poses_A"])}
    with TemporaryDirectory() as d:
        path = Path(d) / "shapes.cif"
        kestrel.append(case.ligand, path, seed=SEARCH["seed"] + 14)
        rule = CURRENTS["unbiased"]
        current = case._search(
            path,
            SEARCH["budget"],
            SEARCH["seed"] + rule.seed_offset,
            BINARY,
            contacts=True,
            spacing=rule.spacing,
        )
        counts["third"] = len(current["poses_A"])
        triple = combine_pools(base, current)
        population = {} if trial else None
        out["third"] = choose(case, triple, energy, force, population=population)[1]
        if trial:
            ballots = outrigger.proposals(case.graph, counts["base"], **population)
            if not np.allclose(
                ballots["mode"], out["third"]["first"], rtol=0.0, atol=1e-8
            ):
                raise AssertionError("Control differs from original vote")
            out["vote"] = ballots
        combined = triple
        for mode in ("gimbal", "marlinspike"):
            trials = propose(case.graph, base["poses_A"], scores, mode)
            counts[mode + "_trials"] = len(trials)
            counts[mode] = 0
            out[mode] = first
            if len(trials):
                extra = refine(case, path, trials, spacing=rule.spacing)
                counts[mode] = len(extra["poses_A"])
                if counts[mode]:
                    pool = combine_pools(base, extra)
                    out[mode] = choose(case, pool, energy, force)[1]
                    combined = combine_pools(combined, extra)
        out["combined"] = (
            choose(case, combined, energy, force)[1]
            if combined is not triple
            else out["third"]
        )
    return out, counts


def check(row, *, root, corpus, energy, force, trial=False):
    if row["split"] != "valid":
        raise ValueError("Only validation rows are allowed")
    rotors = None
    try:
        case, original = request(row, corpus, root)
        rotors = rdMolDescriptors.CalcNumRotatableBonds(case.graph)
        proposals, counts = predict(case, energy, force, trial=trial)
    except (OSError, RuntimeError, ValueError) as e:
        return row, None, {"rotors": rotors}, str(e)
    ref = reference(row, original, corpus)
    results = {
        f"{mode}/{key}": float(label_rmsd(proposals[mode][key], ref, original).min())
        for mode in METHODS
        for key in MEASURES
    }
    if trial:
        results.update(
            {
                f"vote/{name}": float(label_rmsd(xyz, ref, original).min())
                for name, xyz in proposals["vote"].items()
            }
        )
    return row, results, dict(rotors=rotors, **counts), None


def validate(args):
    energy = Score.load(args.energy)
    force = Leeway.load(args.force)
    count = parameter_count(
        energy, force=force, basin="mode", drift=True, current="unbiased"
    )
    if args.count <= 0 or args.offset < 0 or args.workers <= 0:
        raise ValueError("Invalid validation request")
    rows = [r for r in roster()[args.offset :] if r["split"] == "valid"][: args.count]
    if len(rows) != args.count:
        raise ValueError("Insufficient validation cases")
    (args.root / "ligands").mkdir(exist_ok=True, parents=True)
    operation = partial(
        check,
        root=args.root,
        corpus=args.corpus,
        energy=energy,
        force=force,
        trial=args.outrigger,
    )
    results, stats = [], []
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (row, scores, status, error) in enumerate(pool.map(operation, rows), 1):
            results.append([row, scores])
            stats.append(status)
            if error:
                print("miss", row["pair"], error, flush=True)
            if i <= 3 or i == len(rows) or i % 50 == 0:
                print(i, round(perf_counter() - start, 1), flush=True)
    methods = [f"{mode}/{key}" for mode in METHODS for key in MEASURES]
    if args.outrigger:
        methods.extend(f"vote/{name}" for name in outrigger.METHODS)
    report = dict(
        rows=results,
        stats=stats,
        geometry=metric(results, methods),
        parameters=count,
        energy=signature(args.energy),
        force=signature(args.force),
        search=SEARCH,
        offset=args.offset,
        binary=signature(BINARY),
        roster=ROSTER,
    )
    with args.output.open("x") as file:
        json.dump(report, file, allow_nan=False)
    if report["geometry"]["all"]["missing"] > len(rows) * 0.01:
        raise ValueError("Too many failed validation rows")
    for mode in METHODS:
        print(
            mode,
            *(
                report["geometry"]["all"]["scores"][f"{mode}/{key}"]["correct"]
                for key in MEASURES
            ),
        )


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "corpus", "energy", "force", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--offset", type=int, default=10000)
    parser.add_argument("--count", type=int, default=1600)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--outrigger", action="store_true")
    validate(parser.parse_args())
