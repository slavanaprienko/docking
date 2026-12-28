"""Recompute fixed-frame distances on cached training pools in the Headwaters scoring environment.

This table is a geometry diagnostic. No filtering or adaptation takes place at
inference. Official hit rates require the separate 20 checks on written poses.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import multiprocessing
from time import monotonic

import numpy as np

from docking.tributary.output import positioned
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.physical import setup, read_records


def frozen_graph(molecule):
    """Approximate the two SDF round trips of the official prediction path."""
    from rdkit import Chem

    block = Chem.MolToMolBlock(molecule)
    read = Chem.MolFromMolBlock(block)
    if read is None:
        raise ValueError("Training conformer failed the SDF round trip")
    written = Chem.MolToMolBlock(read)
    return Chem.MolFromMolBlock(written, sanitize=False, removeHs=False)


def measured(truth, query, poses):
    from posebusters.modules.rmsd import robust_rmsd
    from rdkit import Chem
    from rdkit.Chem.rdMolAlign import CalcRMS

    ref = Chem.RemoveHs(truth, sanitize=False)
    graph = Chem.RemoveHs(frozen_graph(query), sanitize=False)
    conformer = graph.GetConformer()
    if poses.shape[1:] != (graph.GetNumAtoms(), 3) or not np.isfinite(poses).all():
        raise ValueError("Misaligned pose coordinates")
    distances = []
    # Full bond rematching is only needed when the direct comparison fails.
    for xyz in poses:
        xyz = np.round(xyz.astype(np.float64), 4)
        conformer.SetPositions(xyz)
        try:
            rms = CalcRMS(ref, graph, symmetrizeConjugatedTerminalGroups=True)
        except RuntimeError:
            rms = robust_rmsd(truth, frozen_graph(positioned(query, xyz)))
        if not np.isfinite(rms) or rms < 0:
            raise ValueError("Unscored training pose")
        distances.append(float(rms))
    return distances


def evaluate(job):
    from rdkit import Chem

    kit, root, row, key = job
    tr, _ = setup(kit)
    i = row["id"]
    p = root / (i + ".npz")
    if p.is_symlink() or sha(p) != row["sha256"]:
        raise ValueError("Changed pose file")
    with np.load(p, allow_pickle=False) as buf:
        poses = buf[key]
    if len(poses) != row["poses"]:
        raise ValueError("Incomplete pool")
    mol, _ = tr.targets.molecule(tr.data.read(i, "query.sdf"))
    truth = Chem.MolFromMolBlock(
        tr.data.read(i, "truth.sdf").decode(), sanitize=False, removeHs=False
    )
    if truth is None:
        raise ValueError("Unusable training label")
    return dict(id=i, pool_sha256=row["sha256"], rmsd=measured(truth, mol, poses))


def run(kit, root, out, key="xyz", workers=8):
    from docking_benchmarks.poses import make_evaluator

    make_evaluator()
    with Training(kit) as data:
        main = load(root / "manifest.json")
        entries = read_records(root)
        if (
            main["data"] != data.provenance()
            or main["jobs_sha256"] != digest(entries)
            or [r["id"] for r in entries] != data.ids
        ):
            raise ValueError("Expected the full training roster")
        out.mkdir(parents=True, exist_ok=False)
        start = monotonic()
        results = []
        with (
            ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool,
            (out / "jobs.jsonl").open("x") as f,
        ):
            tasks = [(kit, root, row, key) for row in entries]
            for row in pool.map(evaluate, tasks, chunksize=6):
                results.append(row)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                if len(results) % 500 == 0:
                    print(
                        len(results), f"cases in {monotonic() - start:.1f}s", flush=True
                    )
        write(
            out / "manifest.json",
            dict(
                pool=digest(main),
                data=data.provenance(),
                key=key,
                source=sha(__file__),
                jobs_sha256=digest(results),
                case_count=len(results),
                pose_count=sum(len(row["rmsd"]) for row in results),
            ),
        )
        print("Registered graph distances finished", len(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--key", default="xyz")
    parser.add_argument("--workers", type=int, default=8)
    run(**vars(parser.parse_args()))
