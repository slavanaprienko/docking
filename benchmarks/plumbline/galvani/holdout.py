"""Separate predictions from scoring on the external family split.

Predict receives ligand graphs and frozen nominations only. Evaluate checks
their receipts and then aligns the external experimental poses. The score
here is geometry alone in the receptor frame, before the benchmark guard.
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.pareto.stage import sha
from benchmarks.plumbline.extend import read_graph
from benchmarks.plumbline.generate import ROSTER

from .fit import read_manifest
from .predict import METHODS, load, vote
from .sample import select


def predict_one(job, *, lists, out, equations):
    key, event = job
    if event["status"] == "failed":
        return dict(pair=key, error="sampling")
    path = lists / "valid" / (key + ".npz")
    ligand = lists / "ligands" / (key.split("__")[0] + ".cif")
    if event["sha"] != sha(path):
        raise ValueError("Unsealed validation arrays")
    with np.load(path, allow_pickle=False) as f:
        if "labels" in f or any(
            str(f[k]) != v
            for k, v in dict(
                pair=key, roster=ROSTER, split="valid", ligand=sha(ligand)
            ).items()
        ):
            raise ValueError("Mislabeled external validation example")
        arrays = dict(f)
    graph = read_graph(ligand)
    decision = vote(graph, arrays, equations)
    result = out / (key + ".npy")
    np.save(result, np.stack([decision[k][1] for k in METHODS]), allow_pickle=False)
    return dict(
        pair=key,
        selected=[decision[k][0] for k in METHODS],
        fallback=[k for k in METHODS if decision[k][2]],
        ligand_fallback=bool(arrays["ligand_fallback"]),
        ligand=sha(ligand),
        sha=sha(result),
    )


def evaluate_one(job, *, lists, corpus, out, methods=METHODS):
    from benchmarks.cpu.frontier.generate_sieve import label_rmsd
    from benchmarks.plumbline.backstay import reference

    row, event = job
    key = row["pair"]
    suffix = dict(pair=key, family=row["family"], redock=row["redock"])
    if event.get("error"):
        return dict(**suffix, error=event["error"])
    query = key.split("__")[0]
    path = out / (key + ".npy")
    ligand = lists / "ligands" / (query + ".cif")
    if sha(path) != event["sha"] or sha(ligand) != event["ligand"]:
        raise ValueError("Changed validation predictions or ligand")
    xyz = np.load(path, allow_pickle=False)
    original = read_graph(corpus / query / "ligand.cif")
    graph = read_graph(ligand)

    def topology(g):
        return [
            (a.GetAtomicNum(), sorted(b.GetIdx() for b in a.GetNeighbors()))
            for a in g.GetAtoms()
        ]

    if topology(original) != topology(graph) or xyz.shape != (
        len(methods),
        graph.GetNumAtoms(),
        3,
    ):
        raise ValueError("Atom order differs in the independent conformer")
    try:
        ref = reference(row, original, corpus)
        rmsd = label_rmsd(xyz, ref, original)
    except ValueError as error:
        if str(error) not in (
            "Unresolved training alignment",
            "Unresolved query automorphism enumeration",
        ):
            raise
        return dict(**suffix, error=str(error))
    return dict(**suffix, rmsd=dict(zip(methods, rmsd.tolist(), strict=True)))


def predict(a):
    rows, events, source = read_manifest(a.lists, "valid", a.limit)
    spec, _, equations = load(a.equations, a.weights, a.train_limit)
    if source != dict(spec, panel="valid", n=len(rows)):
        raise ValueError("Different search or field generation at validation")
    root = a.output
    root.mkdir(parents=True, exist_ok=False)
    predict_fn = partial(predict_one, lists=a.lists, out=root, equations=equations)
    path = root / "predictions.jsonl"
    start = perf_counter()
    with ProcessPoolExecutor(a.workers) as pool, path.open("x") as f:
        jobs = [(r["pair"], events[r["pair"]]) for r in rows]
        for i, event in enumerate(pool.map(predict_fn, jobs, chunksize=10), 1):
            if event["pair"] != jobs[i - 1][0]:
                raise ValueError("Unexpected prediction order")
            f.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            if i % 500 == 0 or i == len(jobs):
                print(
                    "predicted",
                    i,
                    len(jobs),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
    stamp = dict(
        seal=sha(a.lists / "valid.seal"),
        model=sha(a.equations / "seal.sha"),
        rows=len(rows),
        roster=ROSTER,
        methods=METHODS,
        data=sha(path),
    )
    (root / "prediction.json").write_text(json.dumps(stamp, sort_keys=True) + "\n")


def evaluate(a, *, methods=METHODS, poses=None):
    rows = select("valid", a.limit)
    root = a.output
    stamp = json.loads((root / "prediction.json").read_bytes())
    path = root / "predictions.jsonl"
    if (
        stamp["data"] != sha(path)
        or stamp["roster"] != ROSTER
        or stamp["seal"] != sha(a.lists / "valid.seal")
        or tuple(stamp["methods"]) != methods
        or stamp["rows"] != len(rows)
    ):
        raise ValueError("External validation commitment changed")
    events = [json.loads(x) for x in path.read_bytes().splitlines()]
    if [r["pair"] for r in events] != [r["pair"] for r in rows]:
        raise ValueError("Missing or duplicate predictions")
    op = partial(
        evaluate_one, lists=a.lists, corpus=a.corpus, out=poses or root, methods=methods
    )
    counts = Counter()
    errors = Counter()
    result = root / "geometry.jsonl"
    with ProcessPoolExecutor(a.workers) as pool, result.open("x") as f:
        for event in pool.map(op, zip(rows, events, strict=True), chunksize=16):
            if event.get("error"):
                errors[event["error"]] += 1
            else:
                counts.update(k for k, x in event["rmsd"].items() if x <= 2)
            f.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    print(
        "rows", len(rows), "misses from errors", dict(errors), "geometry", dict(counts)
    )
    (root / "evaluated.sha").write_text(sha(result) + "  geometry.jsonl\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="command", required=True)
    for name, paths in (
        ("predict", ("equations", "weights")),
        ("evaluate", ("corpus",)),
    ):
        q = subs.add_parser(name)
        for key in ("lists", "output", *paths):
            q.add_argument(key, type=Path)
        q.add_argument("--limit", type=int)
        q.add_argument("--workers", type=int, default=1)
        if name == "predict":
            q.add_argument("--train-limit", type=int)
    RDLogger.DisableLog("rdApp.*")
    args = p.parse_args()
    if args.command == "predict":
        predict(args)
    else:
        evaluate(args)
