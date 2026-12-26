"""Fit a binding-mode score on additional, distinct external training pairs."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger
from threadpoolctl import threadpool_limits

from docking.plumbline.model import Score
from docking.plumbline.telltale import LIMIT, SETTINGS, observe, validate
from .extend import read_graph, specification
from .fit import Batch, fit
from .generate import roster, ROSTER
from .validate import read, metric


def encode(row, *, root, spec, base):
    data = read(root, row, spec)
    if data is None:
        return None
    terms, y, _ = data
    pair = row["pair"]
    graph = read_graph(root / "ligands" / (pair.split("__")[0] + ".cif"))
    with np.load(root / "pools" / (pair + ".npz")) as z:
        ids, t = observe(graph, z["poses_A"], base(terms))
    return t, y[ids]


def batch(rows, sets):
    actual = [
        (row, result)
        for row, result in zip(rows, sets, strict=True)
        if result is not None
        and len(result[1]) >= 2
        and result[1].min() <= 4.0
        and np.ptp(result[1]) > 0.25
    ]
    if not actual:
        raise ValueError("No valid training lists")
    names = actual[0][1][0].names
    x = np.zeros((len(actual), LIMIT, len(names)), np.float32)
    y = np.full(x.shape[:2], np.inf, np.float32)
    for i, (row, (t, r)) in enumerate(actual):
        if row["split"] != "train" or t.names != names:
            raise ValueError("Population fit requires matching external training examples")
        x[i, : len(r)] = t.matrix
        y[i, : len(r)] = r
    return Batch(
        x,
        y,
        np.zeros(y.shape),
        names,
        [row for row, _ in actual],
        {"missing_or_far": len(rows) - len(y)},
    )


def experiment(args):
    args.output.mkdir(parents=True, exist_ok=False)
    run = json.loads(args.base.with_suffix(".run.json").read_bytes())
    boundary = run["limit"]
    if run["registered"] != ROSTER or not boundary or boundary >= args.limit:
        raise ValueError("Choose a new training suffix beyond the frozen base score")
    base = Score.load(args.base)
    spec = specification(args.root, tuple(run.get("additions", ())))
    rows = roster()[: args.limit]
    first = [row for row in rows[:boundary] if row["split"] == "train"]
    train = [row for row in rows[boundary:] if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "valid"]
    if {row["pair"] for row in first} & {row["pair"] for row in train}:
        raise ValueError("A fitting pair was reused")
    if {row["family"] for row in first + train} & {row["family"] for row in test}:
        raise ValueError("Validation accession in training")
    train_fn = partial(encode, root=args.root, spec=spec, base=base)
    start = perf_counter()
    RDLogger.DisableLog("rdApp.*")
    with threadpool_limits(1), ProcessPoolExecutor(args.workers) as pool:
        examples = batch(train, pool.map(train_fn, train, chunksize=8))
        print("Loaded", len(examples.rows), examples.skip, round(perf_counter() - start, 1), flush=True)
        stages = {}
        for ridge in args.ridge:
            model, stats = fit(
                examples,
                "full",
                ridge=ridge,
                balance=0.45,
                width=1.6,
                marginal=args.marginal,
                use_box=True,
                steps=100,
            )
            count = validate(base, model)
            name = f"support-{ridge}"
            stages[name] = model
            model.save(args.output / (name + ".json"))
            meta = dict(
                registered=ROSTER,
                start=boundary,
                end=args.limit,
                settings=SETTINGS,
                accepted=len(examples.rows),
                skipped=examples.skip,
                ridge=ridge,
                marginal=args.marginal,
                base=sha256(args.base.read_bytes()).hexdigest(),
                total=count,
                **stats,
                selection=sha256("\n".join(r["pair"] for r in examples.rows).encode()).hexdigest(),
            )
            (args.output / (name + ".run.json")).write_text(json.dumps(meta, indent=2) + "\n")
            print("Fit", name, count, round(perf_counter() - start, 1), flush=True)
        results = []
        for row, item in zip(test, pool.map(train_fn, test, chunksize=8), strict=True):
            d = None
            if item is not None:
                t, y = item
                d = {"base": float(y[0]), "pool": float(y.min())}
                for k, m in stages.items():
                    d[k] = float(y[m(t).argmax()])
            results.append((row, d))
    methods = ["base", "pool", *stages]
    table = metric(results, methods)
    for name in methods:
        print(
            name,
            *(group["scores"][name]["correct"] for group in table.values()),
            table["all"]["scores"][name]["per_protein"],
        )
    (args.output / "validation.json").write_text(json.dumps(dict(geometry=table, rows=results)) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--ridge", type=float, nargs="+", default=[0.01, 0.05, 0.20])
    p.add_argument("--marginal", type=float, default=0.7)
    p.add_argument("--workers", type=int, default=1)
    experiment(p.parse_args())
