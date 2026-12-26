"""Optional analytical terms from saved coordinates, without re-running search."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import json
from pathlib import Path
import time

import gemmi
import numpy as np
from rdkit import RDLogger

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.plumbline.basis import Terms
from docking.plumbline.model import CAP
from docking.plumbline.caravel import describe as shells
from docking.refine.choice import _native as contacts
from docking.refine.choice._environment import AtomEnvironment
from docking.plumbline.catenary import strain
from docking.plumbline.wake import agreement
from docking.plumbline.sounding import contrast
from docking.plumbline.fathom import chemistry
from docking.plumbline import cove, littoral, nacre
from docking.refine.rigid._native import library
from docking.refine import physics
from .generate import roster

PROTEIN = ("fathom", "caravel", "nacre", "cove", "littoral", "meniscus")


@lru_cache(maxsize=128)
def read_graph(path):
    return heavy_graph(read_ccd_block(gemmi.cif.read_file(str(path)).sole_block())[0])


def extra(root, row, family, corpus=None):
    pair = row["pair"]
    if family == "sounding":
        spec = specification(root, ())
        with np.load(root / "features" / (pair + ".npz")) as features:
            if str(features["signature"]) != spec["signature"]:
                raise ValueError("Physical term order mismatch")
            return contrast(Terms(spec["names"], features["x"]))
    q = pair.split("__")[0]
    graph = read_graph(root / "ligands" / (q + ".cif"))
    with np.load(root / "pools" / (pair + ".npz")) as z:
        if tuple(z["ccd_names"]) != tuple(
            a.GetProp("ccd_name") for a in graph.GetAtoms()
        ):
            raise ValueError("Mismatched atom order")
        if family in PROTEIN:
            receptor = corpus / pair.split("__")[1] / "receptor.cif"
            ligand = root / "ligands" / (q + ".cif")
            if family == "caravel":
                env = AtomEnvironment.from_files(receptor, ligand)
                a = contacts.transform(
                    contacts.kernels(library()),
                    env,
                    z["poses_A"],
                    tuple(z["ccd_names"]),
                    1,
                )
                return shells(a)
            typed = physics.encode(
                receptor, ligand, z["ccd_names"], z["poses_A"], native=library()
            )
            if family == "nacre":
                return nacre.measure(typed)
            if family == "cove":
                return cove.measure(typed)
            if family == "meniscus":
                joined = cove.measure(typed, paired=True)
                return Terms(cove.MENISCUS, joined.matrix[:, len(cove.NAMES) :])
            if family == "littoral":
                return littoral.measure(typed)
            return chemistry(typed.matrix(), len(typed.names))
        if family == "wake":
            return agreement(graph, z["poses_A"], z["native_energy"])
        if family == "strain":
            return strain(graph, z["poses_A"])
        raise ValueError("Unknown energy term set")


def store(row, *, root, family, corpus=None):
    directory = root / family
    pair = row["pair"]
    if not (root / "pools" / (pair + ".npz")).is_file():
        return "missing"
    if family == "sounding" and not (root / "features" / (pair + ".npz")).is_file():
        return "missing"
    target = directory / (pair + ".npz")
    if target.exists():
        return "cached"
    terms = extra(root, row, family, corpus)
    temp = target.with_suffix(".pending.npz")
    writer = np.savez_compressed if family in PROTEIN else np.savez
    writer(temp, x=terms.matrix, signature=terms.signature, pair=pair)
    if not (directory / "terms.json").is_file():
        tmp = target.with_suffix(".pending.json")
        tmp.write_text(json.dumps(dict(names=terms.names, signature=terms.signature)))
        tmp.replace(directory / "terms.json")
    temp.replace(target)
    return "ok"


@lru_cache(maxsize=16)
def specification(root, sets):
    if "meniscus" in sets and "cove" not in sets:
        raise ValueError("Paired surface terms require the direct surface calculation")
    directories = [root] + [root / name for name in sets]
    items = [json.loads((folder / "terms.json").read_bytes()) for folder in directories]
    for item in items:
        if Terms(tuple(item["names"]), np.empty(0)).signature != item["signature"]:
            raise ValueError("Energy term signature mismatch")
    names = [k for item in items for k in item["names"]]
    columns = None
    surfaces = len(set(sets) & {"nacre", "cove"})
    if surfaces:
        columns = [
            i
            for i, k in enumerate(names)
            if ("nacre" not in sets or nacre.retained(k))
            and ("cove" not in sets or cove.retained(k, "nacre" in sets))
        ]
        if len(columns) != len(names) - 108 * surfaces or "caravel" not in sets:
            raise ValueError("Surface terms require a complete Caravel basis")
        names = [names[i] for i in columns]
    if len(set(names)) != len(names) or len(names) > CAP:
        raise ValueError("Duplicate or excessive energy terms")
    return dict(
        names=tuple(names),
        signature=items[0]["signature"],
        columns=columns,
        extra={
            d: a["signature"] for d, a in zip(directories[1:], items[1:], strict=True)
        },
    )


def combine(x, spec, pair, indices=None):
    matrices = [x]
    for path, signature in spec.get("extra", {}).items():
        with np.load(path / (pair + ".npz")) as z:
            if str(z["signature"]) != signature or str(z["pair"]) != pair:
                raise ValueError("Term order or identity mismatch")
            matrices.append(z["x"])
    if indices is not None:
        matrices = [m[indices] for m in matrices]
    all_terms = matrices[0] if len(matrices) == 1 else np.column_stack(matrices)
    return all_terms if spec.get("columns") is None else all_terms[:, spec["columns"]]


if __name__ == "__main__":
    from collections import Counter

    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "family",
        choices=("strain", "wake", "sounding", *PROTEIN),
    )
    p.add_argument("--corpus", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--split", choices=("train", "valid"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    (args.root / args.family).mkdir(exist_ok=True)
    rows = roster()[args.offset : args.limit]
    if args.split:
        rows = [row for row in rows if row["split"] == args.split]
    start = time.monotonic()
    counts = Counter()
    RDLogger.DisableLog("rdApp.*")
    if args.family in PROTEIN and args.corpus is None:
        p.error("Receptor terms require --corpus")
    operation = partial(store, root=args.root, family=args.family, corpus=args.corpus)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, state in enumerate(pool.map(operation, rows, chunksize=8), 1):
            counts[state] += 1
            if i % 500 == 0 or i == len(rows):
                print(i, dict(counts), round(time.monotonic() - start, 1), flush=True)
