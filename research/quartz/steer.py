"""Apply Gimbal weights to the unchanged Jade prediction path."""

from pathlib import Path
import argparse
import numpy as np
from docking.rapids import ford, jade, sluice, wick
from docking.tributary import eddy
from research.rapids import course
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_case, read_jobs, run_jobs
from . import gimbal, pools, bearing

METHODS = ("jade", "contact", "mapped", "exchange", "shape", "frame")


def read_models(t, root, evidence):
    trained = load(root / "gimbal.json")
    p = evidence["pools"]["reach"]
    if (
        trained["source"] != sha(gimbal.__file__)
        or trained["data"] != t.provenance()
        or trained["bearing"] != sha(bearing.__file__)
        or trained["pool"]["coordinates"] != p["coordinates"]
        or trained["pool"]["pool"] != p["search"]
        or trained["pool"]["features"] != p["features"]
        or trained["sha256"] != digest(trained["models"])
    ):
        raise ValueError("Incorrect orientation fits")
    weights = {}
    for k, (fit, check) in enumerate(t.folds, 1):
        v = trained["models"][str(k)]
        if (
            v["fit"] != digest(fit)
            or v["check"] != digest(check)
            or set(v["models"]) != set(METHODS)
        ):
            raise ValueError("Different training folds")
        a = np.asarray([v["models"][name] for name in METHODS])
        if a.shape != (len(METHODS), 373) or not np.isfinite(a).all():
            raise ValueError("Unexpected coefficient set")
        weights[k] = a
    return weights, digest(trained)


def predict(job):
    r, beta, previous, out = job
    system, xyz, x = pools.inputs(r)
    if not np.allclose(beta[0], r.rank, rtol=1.0e-8, atol=1.0e-11):
        raise ValueError("Did not reproduce the control fit")
    guard = sluice.Clearance(system)
    field = eddy.Field(system)
    positions = []
    for b in beta:
        modes = ford.Modes.select(system, xyz, x @ b)
        mean = jade.choose(system, modes, "local")[2]
        final = wick.ease(
            system, guard.retract(field.step(mean, r.force, 1.0), 0.80), guard
        )
        positions.append(final)
    if previous["id"] != r.key or not np.array_equal(
        positions[0], read_case(r.root / "paired-ring", previous)["xyz"][0]
    ):
        raise ValueError("Different control selection")
    return course.save(guard, out, r.key, r.fold, np.stack(positions))


def run(kit, root, out, workers):
    with Training(kit) as t:
        cases, info = pools.roster(t, root)
        models, fp = read_models(t, root, info)
        prior = read_jobs(root / "paired-ring")
        out.mkdir(exist_ok=False)
        jobs = [(r, models[r.fold], p, out) for r, p in zip(cases, prior, strict=True)]
        rows = run_jobs(jobs, predict, out, workers)
        if [v["id"] for v in rows] != t.ids:
            raise ValueError("Missing check cases")
        write(
            out / "manifest.json",
            dict(
                **info,
                models=fp,
                names=METHODS,
                source=sha(__file__),
                jobs_sha256=digest(rows),
                coefficients=679,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    run(**vars(parser.parse_args()))
