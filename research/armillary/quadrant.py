"""Add fixed-frame training labels to completed and verified case archives.

Run only in the Headwaters score environment. This is a geometry diagnostic.
No first pose counts as recovered until it has passed the separate 20 checks.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import monotonic
import json

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolAlign
from research.tributary.kit import Training, digest, load, sha, write
from research.rapids import channel
from . import capsule


def nominal(mol, xyz, target):
    q = Chem.Mol(mol)
    ref = Chem.Mol(mol)
    ref.GetConformer().SetPositions(np.asarray(target, dtype=float))
    conf = q.GetConformer()
    values = []
    for pose in xyz:
        conf.SetPositions(pose)
        values.append(
            rdMolAlign.CalcRMS(
                q, ref, maxMatches=100000, symmetrizeConjugatedTerminalGroups=True
            )
        )
    return np.array(values)


@lru_cache(maxsize=1)
def tables(kit, controls):
    from docking_benchmarks.poses import make_evaluator

    make_evaluator()
    t = Training(kit)
    ctrl = load(controls / "control.json")
    lookup = load(controls / "registered.json")
    if (
        t.provenance() != ctrl["data"]
        or lookup["control"] != digest(ctrl)
        or lookup["sha256"] != sha(controls / "registered.npz")
    ):
        raise ValueError("Inconsistent reference terms")
    with np.load(controls / "registered.npz", allow_pickle=False) as f:
        return t, ctrl, dict(f)


def one(job):
    kit, controls, folder, out, r = job
    t, ctrl, prev = tables(kit, controls)
    j = r["index"]
    if r["first"] != ctrl["expected"][j] or r["reach"] != ctrl["reach"][j]:
        raise ValueError("Refuse to label an unverified search")
    data = capsule.get(folder, r)
    i = t.ids[j]
    query = t.data.read(i, "query.sdf")
    raw = t.data.read(i, "truth.sdf")
    mol, heavy = t.targets.molecule(query)
    atoms, target = t.targets.map_coordinates(query, raw)
    if heavy != atoms:
        raise ValueError("Wrong graph mapping")
    truth = Chem.MolFromMolBlock(raw.decode(), sanitize=False, removeHs=False)
    d = np.asarray(channel.measured(truth, mol, data["xyz"]))
    a, b = data["counts"][:2]
    y = nominal(mol, data["xyz"][a : a + b], target)
    u, v = prev["offset"][j : j + 2]
    delta = np.max(abs(prev["d"][u:v] - d[a : a + b]))
    if (
        b != v - u
        or delta > 1.0e-8
        or not np.isfinite(y).all()
        or len(d) != r["poses"]
        or not np.isfinite(d).all()
    ):
        raise ValueError(f"Registration mismatch on index {j} ({delta})")
    saved = capsule.put(out, j, d=d, y=y)
    return dict(**saved, case=r["sha256"], error=float(delta), poses=r["poses"])


def run(kit, controls, folder, out, workers, stream=False):
    from docking_benchmarks.poses import make_evaluator
    import sys

    make_evaluator()
    setup = load(folder / "setup.json")
    ctrl = load(controls / "control.json")
    with Training(kit) as data:
        if (
            ctrl["data"] != data.provenance()
            or setup["controls"] != digest(ctrl)
            or setup["pilot"]
        ):
            raise ValueError("Expected the complete training handoff")
    start = monotonic()
    out.mkdir(exist_ok=False)
    rows = []
    inputs = (
        map(json.loads, sys.stdin) if stream else load(folder / "manifest.json")["rows"]
    )
    with (
        ProcessPoolExecutor(workers) as pool,
        (out / "progress.jsonl").open("x") as log,
    ):
        pending = []

        def collect(job):
            row = job.result()
            rows.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if len(rows) in (1, 10, setup["n"]) or len(rows) % 250 == 0:
                print(
                    len(rows),
                    "s",
                    round(monotonic() - start, 1),
                    "max reach delta",
                    max(r["error"] for r in rows),
                    flush=True,
                )

        for r in inputs:
            pending.append(pool.submit(one, (kit, controls, folder, out, r)))
            if len(pending) >= 3 * workers:
                collect(pending.pop(0))
        for f in pending:
            collect(f)
    records = sorted(rows, key=lambda r: r["index"])
    if [r["index"] for r in records] != list(range(setup["n"])):
        raise ValueError("Incomplete training rows")
    write(
        out / "manifest.json",
        dict(
            setup=digest(setup),
            source=sha(__file__),
            distances=sha(channel.__file__),
            codec=sha(capsule.__file__),
            rdkit=rdBase.rdkitVersion,
            rows=records,
            results=digest(records),
        ),
    )


def checked(folder, raw):
    meta = load(folder / "manifest.json")
    setup = load(raw / "setup.json")
    records = load(raw / "manifest.json")
    rows = meta["rows"]
    if (
        meta["source"] != sha(__file__)
        or meta["distances"] != sha(channel.__file__)
        or meta["codec"] != sha(capsule.__file__)
        or meta["setup"] != digest(setup)
        or meta["rdkit"] != "2024.09.1"
        or meta["results"] != digest(rows)
        or any(setup[k] != records[k] for k in setup)
        or [(r["index"], r["case"]) for r in rows]
        != [(j, r["sha256"]) for j, r in enumerate(records["rows"])]
    ):
        raise ValueError("Changed geometry calculation")
    return rows, digest(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "controls", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--stream", action="store_true")
    run(**vars(p.parse_args()))
