"""Attribute finite-difference errors to changes of radial interpolation segment."""

import argparse
from pathlib import Path

import numpy as np

from docking.tributary import chemistry
from ..kit import Training, digest, load, sha, write
from ..sample import packet, read_jobs, run_jobs


def probe(job):
    kit, row = job
    system = chemistry.prepare(*packet(kit).inputs(row["id"]))
    native = system.native()
    from . import _slopes

    raw, jump, crossed = map(np.asarray, _slopes.measure(native))
    np.testing.assert_allclose(
        np.abs(raw), row["gradients"]["direct"], rtol=1.0e-10, atol=1.0e-8
    )
    return dict(
        id=row["id"],
        difference=raw.tolist(),
        crossings=crossed.tolist(),
        segment_change=jump.tolist(),
    )


def main(kit, integrity, output, workers):
    with Training(kit) as t:
        rows = read_jobs(integrity)
        record = load(integrity / "manifest.json")
        if (
            record["jobs_sha256"] != digest(rows)
            or [r["id"] for r in rows] != t.ids
            or record["role"] != "train"
            or record["step"] != 1.0e-6
        ):
            raise ValueError("Unexpected derivative check")
        output.mkdir(parents=True, exist_ok=False)
        results = run_jobs([(kit, row) for row in rows], probe, output, workers)
        if [r["id"] for r in results] != t.ids:
            raise ValueError("Cannot skip a gradient")
        actual, knots, addition = [
            np.concatenate([r[key] for r in results])
            for key in ("difference", "crossings", "segment_change")
        ]
        residual = np.abs(actual - addition)
        threshold = 1.0e-4
        summary = dict(
            components=len(knots),
            crossings=int((knots > 0).sum()),
            discrepancy=int((np.abs(actual) > threshold).sum()),
            discrepancy_without_crossing=int(
                ((np.abs(actual) > threshold) & (knots == 0)).sum()
            ),
            corrected_discrepancy=int((residual > threshold).sum()),
            max_abs_original=float(np.max(np.abs(actual))),
            max_abs_residual=float(np.max(residual)),
            p99_abs_residual=float(np.quantile(residual, 0.99)),
        )
        write(
            output / "manifest.json",
            dict(
                integrity=digest(record),
                role="train",
                job_digest=digest(results),
                probe=sha(Path(__file__).with_name("probe.cpp")),
                threshold=threshold,
                summary=summary,
            ),
        )
        print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("kit", "integrity", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, default=4)
    main(**vars(p.parse_args()))
