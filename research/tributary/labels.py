"""Attach symmetry-aware training labels only after candidate generation is complete."""

import argparse
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from .kit import Training, digest, sha, write
from .sample import machine, packet, read_case, run_jobs, validate_store


def distances(system, xyz, target):
    """In-place RMSD to a training label. Never rotate or align the prediction."""
    if not np.isfinite(xyz).all() or xyz.shape[1:] != (system.GetNumAtoms(), 3):
        raise ValueError("Invalid candidate coordinates")
    q = Chem.Mol(system)
    t = Chem.Mol(system)

    def put(conf, coords):
        for i, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(i, (float(x), float(y), float(z)))

    put(t.GetConformer(), target)
    pred = q.GetConformer()
    rmsd = []
    for pose in xyz:
        put(pred, pose)
        rmsd.append(
            rdMolAlign.CalcRMS(
                q, t, maxMatches=100000, symmetrizeConjugatedTerminalGroups=True
            )
        )
    result = np.asarray(rmsd)
    if not np.isfinite(result).all() or np.any(result < 0):
        raise ValueError("Invalid training RMSD")
    return result


def measure(job):
    kit, samples, row = job
    train = packet(kit)
    i = row["id"]
    poses = read_case(samples, row)
    query = train.data.read(i, "query.sdf")
    mol, indices = train.targets.molecule(query)
    heavy, target = train.targets.map_coordinates(
        query, train.data.read(i, "truth.sdf")
    )
    if heavy != indices:
        raise ValueError("Inconsistent heavy atom order")
    dist = distances(mol, poses["xyz"], target)
    if len(dist) != row["poses"]:
        raise ValueError("Wrong number of candidates")
    return dict(id=i, rmsd=dist.tolist(), pool_sha256=row["sha256"])


def summary(data, ids, dist):
    out = {}
    for task in ("cross", "redock"):
        pos = [j for j, i in enumerate(ids) if data.data.rows[i]["task"] == task]
        gr = np.array([data.data.rows[ids[j]]["group"] for j in pos])
        result = dict(n=len(gr), groups=len(set(gr)))
        for limit in (1.0, 2.0):
            hit = np.array([dist[j] <= limit for j in pos])
            result[str(int(limit))] = dict(
                hits=int(hit.sum()),
                case=float(hit.mean()),
                group=float(np.mean([hit[gr == g].mean() for g in sorted(set(gr))])),
            )
        out[task] = result
    return out


def main(kit, samples, output, workers):
    with Training(kit) as data:
        meta, rows = validate_store(samples, data)
        output.mkdir(parents=True, exist_ok=False)
        jobs = [(kit, samples, r) for r in rows]
        results = run_jobs(jobs, measure, output, workers)
        if [r["id"] for r in results] != data.ids:
            raise ValueError("Incomplete or misordered training targets")
        metrics = {}
        for k in (1, 9, 50, None):
            name = "top_" + str(k) if k else "any"
            metrics[name] = summary(
                data, data.ids, [min(r["rmsd"][:k]) for r in results]
            )
            print(name, metrics[name], flush=True)
        write(
            output / "manifest.json",
            dict(
                data=data.provenance(),
                machine=machine(),
                pool=digest(meta),
                jobs_sha256=digest(results),
                source_sha256=sha(__file__),
                metrics=metrics,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=1)
    main(**vars(p.parse_args()))
