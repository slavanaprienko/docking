"""Materialize charge and hydrogen-bond data once per prepared receptor.

The preparation directory contains SHA-256-named protein streams and state
estimates only. This module cannot read docking requests or poses.
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .bank import Bank
from .charges import AMBER99, PH, electrostatics
from .network import describe
from .prepare import digest


def representation(protein, table):
    q, _, info = electrostatics(protein.atoms, protein.state, table)
    xyz = np.array([a[-1] for a in protein.atoms])
    side = np.array([x[2] not in ("C", "CA", "N", "O", "OXT") for x in protein.atoms])
    density = cKDTree(xyz).query_ball_point(xyz, 6.0, return_length=True) - 1
    # Density of surrounding heavy atoms at a length scale of two solvent shells.
    result = dict(
        xyz=xyz.astype("f4"),
        charge=q.astype("f4"),
        side=side,
        density=density.astype("f4"),
        available=np.array("pka" not in protein.errors),
    )
    for m in ("built", "oriented", "flipped"):
        try:
            g = describe(protein, m)
        except RuntimeError:
            continue
        # These arrays do not encode any ligand or pocket. Index by polar hydrogen.
        parents = g.parent
        result[m + "_h"] = g.h.astype("f4")
        result[m + "_p"] = g.xyz[parents].astype("f4")
        result[m + "_s"] = np.stack((g.contact, g.side[parents]), axis=1)
        result[m + "_a"] = g.xyz[g.acceptor].astype("f4")
        result[m + "_as"] = np.stack(
            (g.satisfied[g.acceptor], g.side[g.acceptor]), axis=1
        )
    return result, info


def make(raw, *, bank, table, root):
    start = perf_counter()
    protein = bank.by_digest(raw)
    arrays, info = representation(protein, table)
    dest = root / (protein.key + ".npz")
    np.savez(dest, **arrays)
    return dict(
        protein=protein.key,
        sha=digest(dest.read_bytes()),
        seconds=round(perf_counter() - start, 6),
        errors=sorted(protein.errors),
        **info,
    )


class Reservoir:
    def __init__(self, root):
        self.root = Path(root)
        source = (self.root / "manifest.json").read_bytes()
        self.seal = digest(source)
        spec = json.loads(source)
        if (
            spec["pH"] != PH
            or spec["charges"] != AMBER99
            or spec["schema"] != "galvani-fields-1"
        ):
            raise ValueError("Unexpected receptor field preparation")
        self.index = spec["index"]
        self.files = spec["files"]
        if set(self.files) != set(self.index.values()):
            raise ValueError("Incomplete receptor fields")

    def load(self, receptor):
        raw = digest(Path(receptor).read_bytes())
        key = self.index[raw]
        path = self.root / (key + ".npz")
        if digest(path.read_bytes()) != self.files[key]:
            raise ValueError("Changed receptor field")
        with np.load(path, allow_pickle=False) as data:
            return key, dict(data)


def run(a):
    bank = Bank(a.bank)
    root = a.output
    root.mkdir(parents=True, exist_ok=False)
    sources = {k: r for r, k in bank.index.items()}
    job = partial(make, bank=bank, table=a.amber, root=root)
    files = {}
    count = Counter()
    t = perf_counter()
    with (
        (root / "stats.jsonl").open("x") as out,
        ProcessPoolExecutor(a.workers) as pool,
    ):
        for i, row in enumerate(pool.map(job, sources.values()), 1):
            out.write(json.dumps(row, sort_keys=True) + "\n")
            files[row["protein"]] = row["sha"]
            count.update(row["errors"])
            if i % 250 == 0 or i == len(sources):
                print(
                    "represented",
                    i,
                    len(sources),
                    dict(count),
                    round(perf_counter() - t, 1),
                    flush=True,
                )
    if set(files) != set(sources):
        raise ValueError("Missing protein field")
    source = {
        k: digest(Path(__file__).with_name(k + ".py").read_bytes())
        for k in ("reservoir", "network", "bank", "charges", "overlay")
    }
    spec = dict(
        schema="galvani-fields-1",
        code=source,
        pH=PH,
        charges=AMBER99,
        bank=bank.seal,
        files=files,
        index=bank.index,
        stats=digest((root / "stats.jsonl").read_bytes()),
    )
    (root / "manifest.json").write_text(json.dumps(spec, sort_keys=True) + "\n")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("bank", "amber", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args())
