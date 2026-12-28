"""Check local geometry and search derivatives on the training inputs. No labels."""

import argparse
from pathlib import Path

import numpy as np
from rdkit import Chem

from docking.tributary import chemistry
from .kit import Training, digest, sha, write
from .sample import packet, read_case, run_jobs, validate_store


def inspect_geometry(system, coordinates):
    """All bond lengths, distances across two bonds, and local signed volumes."""
    xyz = system.ligand[:, :3]
    distances = Chem.GetDistanceMatrix(system.mol)
    result = {}
    for sep, key in ((1, "bond"), (2, "two_bonds")):
        a, b = np.where(np.triu(distances == sep, k=1))
        start = np.linalg.norm(xyz[a] - xyz[b], axis=1)
        end = np.linalg.norm(coordinates[:, a] - coordinates[:, b], axis=2)
        result[key] = dict(
            pairs=len(a), max_abs_A=float(np.max(np.abs(start - end), initial=0.0))
        )

    # Rotating about an axis preserves the signed volume of a center and
    # its neighbors. Ignore centers already coplanar at input precision.
    centers = [j for j, adj in enumerate(system.edges) if len(adj) >= 3]
    if centers:
        a, b, c = np.array([system.edges[j][:3] for j in centers]).T

        def volume(x):
            origin = x[..., centers, :]
            return np.sum(
                np.cross(x[..., a, :] - origin, x[..., b, :] - origin)
                * (x[..., c, :] - origin),
                axis=-1,
            )

        start = volume(xyz)
        keep = np.abs(start) > 1.0e-4
        wrong = int(np.count_nonzero((start * volume(coordinates))[:, keep] <= 0))
        result.update(volumes=int(keep.sum()), inversions=wrong)
    else:
        result.update(volumes=0, inversions=0)
    return result


def inspect(job):
    kit, pool, row = job
    system = chemistry.prepare(*packet(kit).inputs(row["id"]))
    poses = read_case(pool, row)["xyz"]
    geom = inspect_geometry(system, poses)
    pocket = system.native()
    checks = {}
    for name in ("direct", "grid"):
        gradient, numeric = pocket.gradients(name == "grid")
        a, b = map(np.asarray, (gradient, numeric))
        if (
            len(a) != 6 + len(system.hinges)
            or a.shape != b.shape
            or not np.isfinite(a + b).all()
        ):
            raise ValueError("Invalid finite differences")
        checks[name] = list(np.abs(a - b))
    return dict(id=row["id"], poses=len(poses), geometry=geom, gradients=checks)


def main(kit, samples, out, workers):
    with Training(kit) as t:
        meta, rows = validate_store(samples, t)
        out.mkdir(parents=True, exist_ok=False)
        values = run_jobs([(kit, samples, r) for r in rows], inspect, out, workers)
        if [r["id"] for r in values] != t.ids:
            raise ValueError("Wrong training roster")
        geometry = {}
        for k in ("bond", "two_bonds"):
            geometry[k] = dict(
                measured=sum(r["poses"] * r["geometry"][k]["pairs"] for r in values),
                max_abs_A=max(r["geometry"][k]["max_abs_A"] for r in values),
            )
        geometry["local_volume"] = dict(
            measured=sum(r["poses"] * r["geometry"]["volumes"] for r in values),
            inversions=sum(r["geometry"]["inversions"] for r in values),
        )
        gradients = {}
        for name in ("direct", "grid"):
            error = np.concatenate([v["gradients"][name] for v in values])
            gradients[name] = dict(
                components=len(error),
                max_abs=float(error.max()),
                median_abs=float(np.median(error)),
                p99_abs=float(np.quantile(error, 0.99)),
                above_1e_4=int((error > 1.0e-4).sum()),
                above_1e_2=int((error > 1.0e-2).sum()),
            )
        record = dict(
            role="train",
            pool=digest(meta),
            source=sha(__file__),
            cases=len(rows),
            poses=sum(r["poses"] for r in values),
            geometry=geometry,
            derivatives=gradients,
            step=1.0e-6,
            jobs_sha256=digest(values),
        )
        write(out / "manifest.json", record)
        print(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "samples", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    main(**vars(p.parse_args()))
