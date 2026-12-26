"""Shoal tests grid resolution, conformer allocation and early filtering on validation pairs.

Use the same poses to simulate different shortlists. Only search and descriptor
times are measured here. Time the complete command separately after choosing a rule.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.box.generate import target, train_box
from benchmarks.cpu.frontier.generate_sieve import independent_ligand, label_rmsd
from benchmarks.pose_ranking.archive import predict
from docking.plumbline.basis import Terms
from docking.plumbline.basins import Basins
from docking.plumbline.engine import Input
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import RULES, expanded, parameter_count
from docking.plumbline.spindrift import move
from docking.plumbline.undertow import write as write_field
from docking.refine import kestrel
from .generate import roster
from .extend import read_graph
from .validate import metric
from .windrose import union

SEARCHES = {
    "fine": ("full", 0.375, False),
    "coarse": ("full", 0.60, False),
    "half": ("half", 0.375, False),
    "rings": ("half", 0.375, True),
    "broad": ("half", 0.60, True),
}
PAIRS = {"split": ("half", "rings"), "hybrid": ("half", "broad")}
# Keep the start coordinates and random seed fixed for the field comparison.
# Two more half searches distinguish an extra seed from a changed potential.
CURRENTS = {
    "half": ("half", 0.375, False, 17, None),
    "broad": ("half", 0.60, True, 31, None),
    "gentle": ("half", 0.60, True, 31, 0.35),
    "strong": ("half", 0.60, True, 31, 1.0),
    "extra": ("half", 0.45, True, 71, None),
    "steer": ("half", 0.45, True, 71, 0.7),
}
CROSSINGS = {
    "hybrid": ("half", "broad"),
    "mild": ("half", "gentle"),
    "swift": ("half", "strong"),
    "triple": ("half", "broad", "extra"),
    "guided": ("half", "broad", "steer"),
    "current": ("half", "broad", "strong"),
}
FILTERS = {
    "center": ("native", "shape", "box"),
    "pairs": ("native", "shape", "box", "pair", "polar", "angular", "burial"),
    "votes": ("native", "shape", "box", "pair", "polar", "angular", "burial", "wake"),
    "packing": ("native", "shape", "box", "local", "site", "peak", "min", "caravel"),
}


def screen(terms: Terms, model: Score):
    weights = np.array([model.weights[name] for name in terms.names])
    masks = np.array(
        [
            [name.split(".", 1)[0] in group for group in FILTERS.values()]
            for name in terms.names
        ]
    )
    scores = np.einsum("ij,jk->ik", terms.matrix, weights[:, None] * masks)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite shortlist scores")
    return {
        name: np.argsort(-scores[:, i], kind="stable") for i, name in enumerate(FILTERS)
    }


def ranking(request, terms, pool, energy, force, gates):
    features = expanded(terms, energy, request.graph, pool)
    score = energy(features)
    mode = RULES["mode"]
    order = np.argsort(-score, kind="stable")
    p = pool["poses_A"]
    context = Basins(p, score, graph=request.graph, limit=mode.limit)
    chosen = int(context.free_energy(mode).argmax())
    selected = {"vote": chosen}
    ids = {"pool": order, "first": order[:1]}
    for k in (9, 50, 128):
        ids["top" + str(k)] = order[:k]
    if gates:
        for name, ranking in screen(features, energy).items():
            for limit in (128, 384):
                key = name + str(limit)
                # Keep the original order for coincident scores.
                take = np.sort(ranking[:limit])
                ids["available_" + key] = take
                g = Basins(p[take], score[take], graph=request.graph, limit=mode.limit)
                selected[key] = take[g.free_energy(mode).argmax()]
    poses = np.unique(np.r_[order[: mode.limit], list(selected.values())])
    y = request.correct(p[poses], np.arange(len(poses)), force, steps=2, flexible=True)
    index = np.searchsorted(poses, order[: mode.limit])
    selected_after = move(
        request.graph,
        y[index],
        score[order[: mode.limit]],
        int(np.flatnonzero(order == chosen)[0]),
    )
    result = {k: y[np.searchsorted(poses, i)] for k, i in selected.items()}
    result["mean"] = selected_after
    result["raw_vote"] = p[chosen]
    return result, ids


def trial(row, *, corpus, energy, force, binary, currents=False):
    if row["split"] != "valid":
        raise ValueError("Validation rows only")
    try:
        key = row["pair"]
        query, donor = key.split("__")
        with TemporaryDirectory() as d:
            work = Path(d)
            original = read_graph(corpus / query / "ligand.cif")
            ligand = independent_ligand(original, work, query)
            graph = read_graph(ligand)
            request = Input(
                corpus / donor / "receptor.cif",
                None,
                ligand,
                graph,
                *train_box(corpus, donor, key, row["redock"]),
            )
            start = perf_counter()
            shapes = work / "extra.cif"
            receipt = kestrel.append(ligand, shapes, seed=31)
            costs = {
                "conformers": perf_counter() - start,
                "added": len(receipt["selected"]),
            }
            runs = {}
            # Rotate order deterministically to spread out first-use cache costs.
            if currents:
                field = work / "undertow.dat"
                write_field(field, force)
                searches, pairs = CURRENTS, CROSSINGS
            else:
                searches = {
                    k: (*v, 31 if v[2] else 17, None) for k, v in SEARCHES.items()
                }
                pairs = PAIRS
            names = list(searches)
            start = int(sha256(key.encode()).hexdigest()[:8], 16) % len(names)
            for method in names[start:] + names[:start]:
                budget, spacing, extra, seed, strength = searches[method]
                t = perf_counter()
                p = predict(
                    binary,
                    request.receptor,
                    shapes if extra else ligand,
                    request.center,
                    request.size,
                    seed=seed,
                    undertow=field if strength else None,
                    pair_strength=strength or 1.0,
                    threads=1,
                    budget=budget,
                    spacing=spacing,
                    pocket_triplets=extra,
                    fragment_beam=extra,
                )
                u = perf_counter()
                if tuple(p["ccd_names"]) != request.names or "ranked_indices" in p:
                    raise ValueError("Atom order changed or ranker present")
                runs[method] = (request.features(p, energy), p)
                costs[method] = (len(p["poses_A"]), u - t, perf_counter() - u)
            estimates = {}
            pools = {}
            for name in (*searches, *pairs):
                t, p = runs[name] if name in runs else union(runs, pairs[name])
                estimates[name] = ranking(
                    request, t, p, energy, force, name in ("fine", "split")
                )
                pools[name] = p["poses_A"]
            ref = target(
                corpus,
                query,
                donor,
                original,
                np.array([a.GetAtomicNum() for a in original.GetAtoms()]),
            )
            results = {}
            for name, (vals, available) in estimates.items():
                rmsd = label_rmsd(pools[name], ref, original)
                results.update(
                    {
                        name + "/" + k: float(rmsd[take].min())
                        for k, take in available.items()
                    }
                )
                labels = label_rmsd(np.stack(list(vals.values())), ref, original)
                results.update(
                    {
                        name + "/" + k: float(y)
                        for k, y in zip(vals, labels, strict=True)
                    }
                )
            return row, results, costs
    except Exception as e:
        return row, None, repr(e)


def run(args):
    rows = [r for r in roster()[args.offset :] if r["split"] == "valid"][: args.count]
    if not rows or len(rows) != args.count or args.offset < 0:
        raise ValueError("Invalid validation cohort")
    energy = Score.load(args.model)
    force = Leeway.load(args.force)
    searches, pairs = (CURRENTS, CROSSINGS) if args.undertow else (SEARCHES, PAIRS)
    params = parameter_count(energy, basin="mode", force=force, drift=True) + int(
        args.undertow
    )
    if params >= 1000:
        raise ValueError("Too many parameters for this validation")
    RDLogger.DisableLog("rdApp.*")
    fn = partial(
        trial,
        corpus=args.corpus,
        energy=energy,
        force=force,
        binary=args.binary,
        currents=args.undertow,
    )
    records = []
    costs = []
    start = perf_counter()
    with (
        args.out.with_suffix(".jsonl").open("x") as f,
        ProcessPoolExecutor(args.workers) as pool,
    ):
        for i, (row, values, t) in enumerate(pool.map(fn, rows), 1):
            if values is None:
                print("Error", row["pair"], t, flush=True)
            records.append((row, values))
            costs.append(t)
            f.write(json.dumps((row, values, t)) + "\n")
            if i <= 4 or i % 25 == 0 or i == len(rows):
                print(i, round(perf_counter() - start, 1), flush=True)
                f.flush()
            if i == 8 and not any(d for _, d in records):
                raise RuntimeError("Every initial comparison failed")
    methods = list(next(v for r, v in records if v))
    table = metric(records, methods)

    def digest(f):
        return sha256(f.read_bytes()).hexdigest()

    args.out.write_text(
        json.dumps(
            dict(
                geometry=table,
                rows=records,
                parameters=params,
                binary=digest(args.binary),
                model=digest(args.model),
                force=digest(args.force),
                times=costs,
                searches=searches,
                pairs=pairs,
                offset=args.offset,
            )
        )
        + "\n"
    )
    for key in (*searches, *pairs):
        print(
            key,
            *[
                table["all"]["scores"][key + "/" + v]["correct"]
                for v in (
                    "pool",
                    "top128",
                    "top50",
                    "top9",
                    "first",
                    "raw_vote",
                    "vote",
                    "mean",
                )
            ],
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("force", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("--undertow", action="store_true")
    p.add_argument("--offset", type=int, default=10000)
    p.add_argument("--count", type=int, default=1600)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args())
