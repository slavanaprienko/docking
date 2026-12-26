"""Test whether contact forces improve the choice of binding mode on a fixed external split."""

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

from benchmarks.box.generate import train_box, target
from benchmarks.cpu.frontier.generate_sieve import independent_ligand, label_rmsd
from docking.plumbline.basins import Basins
from docking.plumbline.basis import Terms
from docking.plumbline.engine import Input
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import expanded, parameter_count, RULES
from docking.plumbline.spindrift import Drift, move
from docking.refine import shearwater
from .generate import roster
from .extend import read_graph
from .validate import metric
from .windrose import generate, SEARCH


def settle(request, pool, energy, force, limit=128):
    """Two force steps. Preserve evidence from the original search population."""
    base = request.features(pool, energy)
    terms = expanded(base, energy, request.graph, pool)
    scores = energy(terms)
    ids = np.argsort(-scores, kind="stable")[:limit]
    x = pool["poses_A"][ids]
    shifted = request.correct(x, np.arange(len(ids)), force, steps=2, flexible=True)
    current = dict(
        poses_A=shifted, ccd_names=pool["ccd_names"], native_energy=pool["native_energy"][ids]
    )
    updated = request.features(current, energy)
    if updated.names != base.names:
        raise ValueError("Contact term order changed")
    # Only recompute quantities that describe the new physical coordinates.
    # Native search energy and agreement among the original search minima are fixed.
    matrix = terms.matrix[ids].copy()
    for i, name in enumerate(base.names):
        if not name.startswith("native."):
            matrix[:, i] = updated.matrix[:, i]
    return x, shifted, scores[ids], energy(Terms(terms.names, matrix))


def smoothing(graph, x, scores, idx, d2):
    # Estimate the local mean displacement, then solve for a realizable nearby pose.
    logp = scores - scores.max() - 0.5 * d2[idx] / 1.5**2
    mass = np.exp(logp - logp.max())
    avg = np.einsum("i,ijk->jk", mass / mass.sum(), x)
    current = x[idx : idx + 1]
    axes = shearwater.joints(graph)
    delta = shearwater.solve(
        shearwater.frame(current, axes), avg[None] - current, stiffness=8.0, max_turn=0.2
    )
    moved = shearwater.apply(current, axes, delta)
    if (
        np.square(moved - current).sum(2).mean() > 0.6**2
        or (
            shearwater.contact_floor(moved, axes) < shearwater.contact_floor(current, axes) - 0.025
        ).any()
    ):
        return x[idx]
    return moved[0]


def predict(request, pool, energy, force):
    graph = request.graph
    x, y, a, b = settle(request, pool, energy, force)
    output = {}
    move2 = np.square(x - y).sum(2).mean(1)
    for label, xyz, score in (
        ("frozen", x, a),
        ("moved", y, a),
        ("average", y, 0.5 * (a + b)),
        ("updated", y, b),
        ("stable", y, 0.5 * (a + b) - move2),
        ("upside", y, np.maximum(a, b)),
    ):
        context = Basins(xyz, score, graph=graph, limit=128)
        ids = context.ids
        reverse = np.argsort(ids)
        d2 = context.distance2[reverse][:, reverse]
        for key in ("equal", "mode"):
            rule = RULES[key]
            index = int(context.free_energy(rule).argmax())
            output[label + "/" + key] = y[index]
            if key == "mode":
                output[label + "/mean"] = smoothing(graph, y, score, index, d2)
    return output


def consensus(request, pool, energy, force):
    """Compare motion before vs after voting on matched, external validation cases."""
    from docking.plumbline.basins import Rule

    graph = request.graph
    terms = expanded(request.features(pool, energy), energy, graph, pool)
    scores = energy(terms)
    ids = np.argsort(-scores, kind="stable")[:128]
    x, s = pool["poses_A"][ids].astype(float), scores[ids]
    y = request.correct(x, np.arange(len(x)), force, steps=2, flexible=True)
    rules = dict(RULES, medoid=Rule(fraction=1.0, temperature=0.7))
    result = {}
    for stage, positions in (("original", x), ("moved", y)):
        context = Basins(positions, s, graph=graph, limit=128)
        for method, rule in rules.items():
            label = stage + "/" + method
            selected = int(context.free_energy(rule).argmax())
            result[label] = y[selected]
            result[label + "/mean"] = move(graph, y, s, selected)
            if method == "mode":
                result[label + "/robust"] = move(graph, y, s, selected, robust=True)
                result[label + "/wide"] = move(graph, y, s, selected, Drift(width=2.0))
                result[label + "/narrow"] = move(graph, y, s, selected, Drift(width=1.0))
    return result


def trial(row, *, corpus, model, force, search):
    pair = row["pair"]
    query, donor = pair.split("__")
    if row["split"] != "valid":
        raise ValueError("This comparison is for validation only")
    try:
        with TemporaryDirectory() as d:
            start = perf_counter()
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
            if search == "mixed":
                pool = request.search(sampling=search)
                positions = consensus(request, pool, model, force)
            else:
                pool, _ = generate(request, *SEARCH[search], tmp)
                positions = predict(request, pool, model, force)
            seconds = perf_counter() - start
            reference = target(
                corpus, query, donor, original, np.array([a.GetAtomicNum() for a in original.GetAtoms()])
            )
            y = label_rmsd(np.stack(list(positions.values())), reference, original)
            return row, dict(zip(positions, y.tolist(), strict=True)), seconds
    except Exception as e:
        return row, None, repr(e)


def run(args):
    rows = [r for r in roster()[args.offset :] if r["split"] == "valid"][: args.count]
    energy = Score.load(args.model)
    force = Leeway.load(args.force)
    count = parameter_count(energy, basin="mode", force=force)
    job = partial(trial, corpus=args.corpus, model=energy, force=force, search=args.search)
    results = []
    start = perf_counter()
    RDLogger.DisableLog("rdApp.*")
    with args.out.with_suffix(".jsonl").open("x") as log, ProcessPoolExecutor(args.workers) as pool:
        for i, (row, d, stats) in enumerate(pool.map(job, rows), 1):
            if d is None:
                print("Error", row["pair"], stats, flush=True)
            log.write(json.dumps((row, d, stats)) + "\n")
            results.append((row, d))
            if i <= 3 or not i % 50 or i == len(rows):
                print(i, round(perf_counter() - start, 1), flush=True)
                log.flush()
            if i == 10 and not any(x for _, x in results):
                raise RuntimeError("Initial cases failed")
    methods = list(next(x for _, x in results if x))
    table = metric(results, methods)
    for k in methods:
        print(
            k,
            *(g["scores"][k]["correct"] for g in table.values()),
            table["all"]["scores"][k]["per_protein"],
        )
    args.out.write_text(
        json.dumps(
            dict(
                geometry=table,
                rows=results,
                parameters=count,
                search=args.search,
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
    p.add_argument("--search", choices=(*SEARCH, "mixed"), default="rings")
    p.add_argument("--offset", type=int, default=10000)
    p.add_argument("--count", type=int, default=1600)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args())
