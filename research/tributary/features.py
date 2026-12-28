"""Measure unlabeled candidates produced by Rill, in the registered order."""

import argparse
from pathlib import Path

from docking.tributary import chemistry, observables
from .kit import Training, digest, sha, write
from .sample import machine, numeric_save, packet, read_case, run_jobs, validate_store


def extract(job):
    kit, directory, out, row = job
    data = packet(kit)
    pool = read_case(directory, row)
    system = chemistry.prepare(*data.inputs(row["id"]))
    x, distance = observables.measure(system.native(), pool)
    fingerprint = numeric_save(out / (row["id"] + ".npz"), x=x, distance=distance)
    return dict(id=row["id"], sha256=fingerprint, pool_sha256=row["sha256"])


def main(kit, samples, output, workers):
    with Training(kit) as data:
        meta, rows = validate_store(samples, data)
        output.mkdir(parents=True, exist_ok=False)
        results = run_jobs(
            [(kit, samples, output, r) for r in rows], extract, output, workers
        )
        if [r["id"] for r in results] != data.ids:
            raise ValueError("Incomplete or misordered measurement roster")
        write(
            output / "manifest.json",
            dict(
                data=data.provenance(),
                machine=machine(),
                pool=digest(meta),
                jobs_sha256=digest(results),
                features=observables.names(),
                code=sha(__file__),
                transform=sha(observables.__file__),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=1)
    main(**vars(p.parse_args()))
