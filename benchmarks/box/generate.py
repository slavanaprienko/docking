"""Make independent search decoys on the registered external training examples."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import sys
import time

import gemmi
import numpy as np
from rdkit import RDLogger

from benchmarks.cpu.frontier import frames
from benchmarks.cpu.frontier.generate_sieve import independent_ligand, label_rmsd
from benchmarks.pose_ranking.archive import predict
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import precision as P, sounder
from docking.refine.context import atom_features
from .plan import random_key, split

WEIGHTS = Path("benchmarks/weights")
LIBRARY = Path("build/libdocking-rigid." + ("dylib" if sys.platform == "darwin" else "so"))
BINARY = Path("build/docking-pose-archive")
RDLogger.DisableLog("rdApp.*")


def train_box(corpus, donor, key, redock):
    # The only product of the co-crystal supplied to the search and ranker
    # is a pair of three-vectors. Jitter makes exact centering unreliable.
    points, _ = frames.ligand_info(corpus, donor)
    rng = np.random.default_rng(random_key("box:" + key))
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) / 2
    size = np.maximum(20.0, hi - lo + 8.0)
    if rng.random() < 0.4:
        size = np.full(3, rng.choice([20.0, 24.0, 28.0]))
    elif rng.random() < 0.25:
        size = np.maximum(18.0, size + rng.uniform(-2.0, 4.0))
    jitter = rng.choice([0.45, 1.0, 1.7, 2.5]) if redock else rng.choice([0.0, 0.0, 0.0, 0.7, 1.5])
    if redock and rng.random() < 0.4:
        center = points.mean(0)
    return center + rng.normal(size=3) * jitter, size


def keep(archive, key, count=128):
    # Preserve the corrected, native and representative diverse candidates.
    # Sampling never consults a training label.
    a = archive.matrix
    rng = np.random.default_rng(random_key("retain:" + key))
    ranked = [np.argsort(-a[:, j], kind="stable") for j in (6, 7, 0, 3, 4)]
    weighted = np.column_stack(ranked).ravel()
    order = np.r_[archive.ordinary, archive.anchors, weighted[:80], rng.permutation(len(a))]
    return np.array(list(dict.fromkeys(order.tolist()))[:count], dtype=np.intp)


def target(corpus, query, donor, graph, elements):
    if query == donor:
        result = frames.ligand_info(corpus, query)
    else:
        result = frames.aligned_marker(corpus, donor, query)
    if result is None:
        raise ValueError("Unresolved training alignment")
    reference, types = result
    with np.load(corpus / query / "coordinates.npz") as data:
        lookup = {name: i for i, name in enumerate(data["ccd_names"])}
    indices = [lookup[a.GetProp("ccd_name")] for a in graph.GetAtoms()]
    if not np.array_equal(elements, types[indices]):
        raise ValueError("Wrong atom order in training label")
    return reference[indices]


def dock(row, root, *, atoms, timeout):
    key = row["pair"]
    query, donor = key.split("__")
    corpus = root / "corpus"
    directory = root / "decoys" / row["split"]
    output = directory / (key + ".npz")
    if output.exists():
        return "cached", key
    receptor = corpus / donor / "receptor.cif"
    graph = heavy_graph(
        read_ccd_block(gemmi.cif.read_file(str(corpus / query / "ligand.cif")).sole_block())[0]
    )
    elements = np.array([a.GetAtomicNum() for a in graph.GetAtoms()])
    ligand = independent_ligand(graph, root / "ligands", query)
    center, size = train_box(corpus, donor, key, query == donor)
    start = time.monotonic()
    pool = predict(
        BINARY,
        receptor,
        ligand,
        center,
        size,
        seed=17,
        ranker=WEIGHTS / "pose-pool.fdpose",
        budget=row["budget"],
        threads=1,
        timeout=timeout,
    )
    x, _, _, _, names, base, ranked = P.validate(pool)
    if tuple(names) != tuple(f"{a.GetSymbol().upper()}{i + 1}" for i, a in enumerate(graph.GetAtoms())):
        raise ValueError("Independent embedding changed heavy atom order")
    if min(len(base), len(ranked)) < 24:
        return "undersized", key
    then = time.monotonic()
    native = P.library(LIBRARY)
    arch = sounder.describe(receptor, ligand, pool, elements, center, size, WEIGHTS / "refinement", native)
    ids = keep(arch, key, 128 if row["split"] == "train" else len(x))
    extra = {}
    if atoms:
        atom_ids = ids[:atoms]
        local, edges = atom_features(receptor, ligand, tuple(names), x[atom_ids], native=native)
        extra.update(atom=local.astype(np.float16), edges=edges, xyz=x[atom_ids])
    scored = time.monotonic()
    # Only the labels below see the aligned training answer.
    ref = target(corpus, query, donor, graph, elements)
    rmsd = label_rmsd(x, ref, graph)
    if atoms:
        extra["reference"] = ref.astype(np.float32)
    temp = output.with_suffix(".pending.npz")
    np.savez_compressed(
        temp,
        schema=sounder.schema(),
        pair=key,
        family=row["family"],
        redock=row["redock"],
        budget=row["budget"],
        count=len(x),
        indices=ids,
        elements=elements,
        features=arch.matrix[ids].astype(np.float16),
        label=rmsd[ids],
        box=np.stack((center, size)),
        **extra,
    )
    temp.replace(output)
    return (
        "ok",
        key,
        len(x),
        len(ids),
        float(rmsd[ids[0]]),
        float(rmsd[ids[:9]].min()),
        float(rmsd.min()),
        round(then - start, 4),
        round(scored - then, 4),
    )


def attempt(row, root, atoms, timeout):
    try:
        return dock(row, root, atoms=atoms, timeout=timeout)
    except Exception as exc:
        return "error", row["pair"], repr(exc)


def run(args):
    root = args.root
    for path in ("ligands", "decoys/train", "decoys/valid"):
        (root / path).mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (root / "roster.jsonl").read_text().splitlines()]
    excluded = set((root / "block.txt").read_text().upper().split())
    if not excluded or len(set(r["pair"] for r in rows)) != len(rows):
        raise ValueError("Missing exclusions or repeated training pair")
    for row in rows:
        q, d = row["pair"].split("__")
        if (
            any(t[:4].upper() in excluded or Path(t).name != t for t in (q, d))
            or row["split"] != split(row["family"])
            or (q == d) != row["redock"]
        ):
            raise ValueError("Training manifest mismatch")
    rows = rows[args.offset : args.limit or None]
    start, counts = time.monotonic(), Counter()
    job = partial(attempt, root=root, atoms=args.atoms, timeout=args.timeout)
    with (root / "generation.jsonl").open("a") as out, ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(job, rows, chunksize=2), 1):
            counts[result[0]] += 1
            out.write(json.dumps(result) + "\n")
            if i <= 10 or i % 200 == 0 or i == len(rows):
                out.flush()
                print(
                    i,
                    round(time.monotonic() - start, 2),
                    dict(counts),
                    result[2:] if i < 11 else "",
                    flush=True,
                )
            if i == 20 and counts["error"] >= 18:
                raise RuntimeError("Preparation failed for most of the initial sample")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--atoms", type=int, default=40)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    run(parser.parse_args())
