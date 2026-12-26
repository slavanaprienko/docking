"""Regenerate native search pools for external fitting, preserving every distinct pose."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

import gemmi
import numpy as np
from rdkit import RDLogger

from benchmarks.box.audit import EXCLUSIONS, TRAINING, verify_pairs
from benchmarks.box.generate import target, train_box
from benchmarks.cpu.frontier.generate_sieve import independent_ligand, label_rmsd
from benchmarks.pose_ranking.archive import predict
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph

ROSTER = "be6db59bbd274d5ca6d31f46276e3c4cd6eb3bba72c1384ffe38b83712e3275d"
BINARY = Path("build/docking-pose-archive")


def roster():
    data = gzip.decompress((TRAINING / "roster.jsonl.gz").read_bytes())
    block = (TRAINING / "excluded.txt").read_bytes()
    if sha256(data).hexdigest() != ROSTER or sha256(block).hexdigest() != EXCLUSIONS:
        raise ValueError("Changed external training sources")
    rows = [json.loads(r) for r in data.splitlines()]
    if len(verify_pairs(rows, set(block.decode().split()))) != 10587:
        raise ValueError("Changed external training roster")
    return rows


def sample(row, *, corpus, out, seed, binary):
    pair = row["pair"]
    path = out / "pools" / (pair + ".npz")
    if path.is_file():
        return ("cached", pair)
    try:
        query, donor = pair.split("__")
        graph = heavy_graph(
            read_ccd_block(gemmi.cif.read_file(str(corpus / query / "ligand.cif")).sole_block())[0]
        )
        ligand = independent_ligand(graph, out / "ligands", query)
        center, size = train_box(corpus, donor, pair, query == donor)
        # Request neither a learned ranker nor a reference. Preserve the search order.
        pool = predict(
            binary,
            corpus / donor / "receptor.cif",
            ligand,
            center,
            size,
            seed=seed,
            threads=1,
            budget=row["budget"],
            timeout=180,
        )
        names = tuple(f"{a.GetSymbol().upper()}{i + 1}" for i, a in enumerate(graph.GetAtoms()))
        if tuple(pool["ccd_names"]) != names or "ranked_indices" in pool:
            raise ValueError("Wrong atom order or unexpected learned ranking")
        xyz = pool["poses_A"]
        ids = pool["baseline_indices"]
        if not len(ids):
            raise ValueError("No native pose")
        # The only access to the aligned training pose is after the search.
        elements = np.array([a.GetAtomicNum() for a in graph.GetAtoms()])
        rmsd = label_rmsd(xyz, target(corpus, query, donor, graph, elements), graph)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **pool, rmsd=rmsd, box=np.stack([center, size]), pair=pair)
        tmp.replace(path)
        return ("ok", pair, len(xyz), float(rmsd[ids[0]]), float(rmsd[ids[:9]].min()), float(rmsd.min()))
    except Exception as exc:
        return ("error", pair, repr(exc))


def run(args):
    rows = roster()[args.offset : args.limit]
    out = args.output
    for name in ("pools", "ligands"):
        (out / name).mkdir(exist_ok=True, parents=True)
    spec = dict(
        roster=ROSTER,
        seed=args.seed,
        binary=sha256(BINARY.read_bytes()).hexdigest(),
        corpus=str(args.corpus.resolve()),
    )
    info = out / "search.json"
    if info.exists() and json.loads(info.read_bytes()) != spec:
        raise ValueError("Refusing to mix different searches")
    info.write_text(json.dumps(spec, sort_keys=True) + "\n")
    worker = partial(sample, corpus=args.corpus, out=out, binary=BINARY, seed=args.seed)
    counts = Counter()
    hits = np.zeros(3, dtype=int)
    start = time.monotonic()
    RDLogger.DisableLog("rdApp.*")
    with (out / "search.jsonl").open("a") as log, ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(worker, rows, chunksize=3), 1):
            counts[record[0]] += 1
            if record[0] == "ok":
                hits += np.array(record[-3:]) <= 2
            log.write(json.dumps(record) + "\n")
            if i <= 5 or i % 200 == 0 or i == len(rows):
                log.flush()
                print(
                    i,
                    round(time.monotonic() - start, 1),
                    dict(counts),
                    hits.tolist(),
                    record if i <= 5 else "",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
