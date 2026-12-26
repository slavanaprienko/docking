"""Separate loss of search coverage from loss of rank on external validation.

Evaluate the same five search streams used in Marlinspike. The three-grid
control and the flexible pool each get exactly two 128-pose votes. The first
vote uses the highest scores. The second gives distinct minima priority.
"""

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
from docking.plumbline.rank import evaluate, expanded, parameter_count, rule
from docking.plumbline.undertow import CURRENTS
from docking.plumbline.weir import Ballot
from docking.refine import kestrel
from .backstay import SEARCH, reference, request, signature
from .generate import ROSTER, roster
from .validate import metric


SCORERS = ("cove", "lanyard")
DEPTHS = (1, 3, 5, 9)
PANEL = ("third", "combined")
MEASURES = ("pool",) + tuple(
    f"{method}/{field}"
    for method in ("standard", "weir")
    for field in (
        "available",
        "first",
        "top3",
        "top5",
        "top9",
        "rose3",
        "rose5",
        "rose9",
    )
)
METHODS = tuple(f"{arm}/{field}" for arm in PANEL for field in MEASURES)


def measure(case, pool, energy, force):
    graph = case.graph
    xyz = pool["poses_A"]
    values = energy(expanded(case.features(pool, energy), energy, graph, pool))
    policy = rule("mode")
    ballots = {
        name: Ballot.choose(graph, xyz, values, policy, spread=name == "weir")
        for name in ("standard", "weir")
    }
    keep = np.unique(
        np.concatenate([np.r_[b.ids, b.ordinary, b.compass] for b in ballots.values()])
    )
    corrected = case.correct(xyz, keep, force, steps=2, flexible=True)
    fields = {"pool": xyz}
    for name, ballot in ballots.items():
        fields[name + "/available"] = xyz[ballot.ids]
        ordinary, rose = ballot.output(graph, corrected, values)
        if not np.array_equal(ordinary[0], rose[0]):
            raise AssertionError("First pose changed with output policy")
        fields[name + "/first"] = ordinary[:1]
        for n in DEPTHS[1:]:
            fields[f"{name}/top{n}"] = ordinary[:n]
            fields[f"{name}/rose{n}"] = rose[:n]
    if set(fields) != set(MEASURES):
        raise AssertionError("Missing search outcome")
    return fields


def prediction(case, energy, force):
    base = case.search(**SEARCH)
    values = evaluate(
        case.features(base, energy), energy, case.graph, base, basin="mode"
    )
    current = CURRENTS["unbiased"]
    with TemporaryDirectory() as d:
        path = Path(d) / "shapes.cif"
        kestrel.append(case.ligand, path, seed=SEARCH["seed"] + 14)
        three = combine_pools(
            base,
            case._search(
                path,
                SEARCH["budget"],
                SEARCH["seed"] + current.seed_offset,
                BINARY,
                contacts=True,
                spacing=current.spacing,
            ),
        )
        combined = three
        for name in ("gimbal", "marlinspike"):
            attempts = propose(case.graph, base["poses_A"], values, name)
            if len(attempts):
                extra = refine(case, path, attempts, spacing=current.spacing)
                if len(extra["poses_A"]):
                    combined = combine_pools(combined, extra)
    first = measure(case, three, energy, force)
    second = first if combined is three else measure(case, combined, energy, force)
    return {
        f"{arm}/{field}": poses
        for arm, record in zip(PANEL, (first, second), strict=True)
        for field, poses in record.items()
    }


def check(row, *, root, corpus, energy, force):
    if row["split"] != "valid":
        raise ValueError("Only validation examples may be evaluated")
    stats = {}
    try:
        case, original = request(row, corpus, root)
        stats["rotors"] = rdMolDescriptors.CalcNumRotatableBonds(case.graph)
        xyz = prediction(case, energy, force)
    except (OSError, ValueError, RuntimeError) as e:
        return row, None, stats, repr(e)
    # No experimental coordinates are available to the selector.
    target = reference(row, original, corpus)
    distances = {
        key: float(label_rmsd(poses, target, original).min())
        for key, poses in xyz.items()
    }
    stats.update({arm: len(xyz[arm + "/pool"]) for arm in PANEL})
    return row, distances, stats, None


def study(args):
    energy = Score.load(args.energy)
    force = Leeway.load(args.force)
    count = parameter_count(
        energy,
        force=force,
        basin="mode",
        drift=True,
        current="unbiased",
        cofactors=True,
        strain_guard=True,
    )
    if args.energy.stem not in SCORERS or args.workers < 1 or args.count <= 0:
        raise ValueError("Invalid study configuration")
    rows = [r for r in roster()[10000:] if r["split"] == "valid"][: args.count]
    if len(rows) != args.count:
        raise ValueError("Unexpected cohort")
    (args.root / "ligands").mkdir(exist_ok=True, parents=True)
    job = partial(check, root=args.root, corpus=args.corpus, energy=energy, force=force)
    results, stats = [], []
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (row, measurements, info, failure) in enumerate(pool.map(job, rows), 1):
            results.append([row, measurements])
            stats.append(info)
            if failure:
                print("miss", row["pair"], failure, flush=True)
            if i <= 3 or i % 50 == 0 or i == len(rows):
                print(i, round(perf_counter() - start, 1), flush=True)
    report = dict(
        rows=results,
        stats=stats,
        geometry=metric(results, METHODS),
        parameters=count,
        energy=signature(args.energy),
        force=signature(args.force),
        search=SEARCH,
        offset=10000,
        binary=signature(BINARY),
        roster=ROSTER,
    )
    with args.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False)
    if report["geometry"]["all"]["missing"] > len(rows) * 0.01:
        raise ValueError("Too many missing poses")
    for name, values in report["geometry"]["all"]["scores"].items():
        print(name, values["correct"], values["sub1"])


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    cli = ArgumentParser(description=__doc__)
    for arg in ("root", "corpus", "energy", "force", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--count", type=int, default=1600)
    cli.add_argument("--workers", type=int, default=1)
    study(cli.parse_args())
