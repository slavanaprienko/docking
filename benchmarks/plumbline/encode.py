"""Cache full precision, label-free Plumbline terms for external search pools."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import time

import numpy as np
from rdkit import RDLogger

from docking.plumbline.basis import describe
from benchmarks.plumbline.generate import roster


def encode(row, *, root, corpus):
    pair = row["pair"]
    source = root / "pools" / (pair + ".npz")
    dest = root / "features" / (pair + ".npz")
    if dest.exists():
        return "cached", pair
    if not source.is_file():
        return "missing", pair
    try:
        query, donor = pair.split("__")
        with np.load(source) as data:
            if str(data["pair"]) != pair:
                raise ValueError("Mismatched training pair")
            pool = {k: data[k] for k in ("poses_A", "native_energy", "ccd_names")}
            terms = describe(
                corpus / donor / "receptor.cif", root / "ligands" / (query + ".cif"), pool, *data["box"]
            )
            temp = dest.with_suffix(".pending.npz")
            np.savez(
                temp,
                x=terms.matrix,
                rmsd=data["rmsd"],
                baseline=data["baseline_indices"],
                signature=terms.signature,
                atoms=len(pool["ccd_names"]),
            )
            if not (root / "terms.json").exists():
                path = root / (pair + ".json")
                path.write_text(json.dumps(dict(signature=terms.signature, names=terms.names), indent=2))
                path.replace(root / "terms.json")
            temp.replace(dest)
        return "ok", pair, len(terms.matrix)
    except Exception as exc:
        return "error", pair, repr(exc)


def run(args):
    rows = roster()[args.offset : args.limit]
    root = args.root
    (root / "features").mkdir(exist_ok=True)
    fn = partial(encode, root=root, corpus=args.corpus)
    counts, poses = Counter(), 0
    RDLogger.DisableLog("rdApp.*")
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool, (root / "encode.jsonl").open("a") as log:
        for i, record in enumerate(pool.map(fn, rows, chunksize=2), 1):
            counts[record[0]] += 1
            if record[0] == "ok":
                poses += record[2]
            log.write(json.dumps(record) + "\n")
            if i <= 4 or i % 200 == 0 or i == len(rows):
                log.flush()
                print(
                    i,
                    int(time.monotonic() - start),
                    poses,
                    dict(counts),
                    record if i < 5 else "",
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args())
