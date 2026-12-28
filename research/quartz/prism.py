"""Prism. Test whether a contact should have a different value in different pockets.

The modifiers come from this input or its unfitted search. They carry no
training averages. Each trial uses one linear energy and the Jade force.
"""

import argparse
from pathlib import Path
import numpy as np

from docking.rapids import cairn, ford, jade, sluice, wick
from docking.tributary import chemistry, eddy
from research.rapids import course, current, loom
from research.tributary.flint import solve_score
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import read_case, read_jobs, run_jobs
from . import pools


CONTEXT = (
    0,
    2,
    3,
    4,
    6,
    8,
    10,
    12,
    13,
    15,
    16,
    17,
    18,
    19,
    22,
    24,
    25,
    26,
    27,
    28,
    29,
    33,
    34,
    35,
    36,
    37,
    38,
    40,
    41,
    42,
    43,
    44,
    45,
    48,
    50,
    51,
    53,
    57,
    61,
    62,
    63,
    69,
    70,
    71,
    72,
    73,
    74,
    75,
    81,
    85,
    86,
    89,
    90,
    95,
    97,
    103,
    104,
    105,
    109,
    110,
)
SCHEDULE = {"facet": 5 * len(CONTEXT), "curve": 300, "ribbon": 3 * len(CONTEXT) + 120}
POLAR = (4, 5, 6, 7, 8, 9, 15)


def environment(system):
    lig = system.ligand[:, 3]
    nearby = system.protein
    focus = np.exp(-np.sum((nearby[:, :3] - system.box[0]) ** 2, axis=1) / (2 * 5.0**2))
    polar = (focus @ np.isin(nearby[:, 3], POLAR)) / max(1e-9, focus.sum())
    # Dimensionless, smooth transitions by molecule size, number of moving
    # bonds, ligand polarity, pocket polarity and local packing.
    return np.tanh(
        np.asarray(
            [
                np.log(len(lig) / 25.0) * 1.8,
                (len(system.hinges) - 5.0) / 4.0,
                (np.mean(np.isin(lig, POLAR)) - 0.25) / 0.15,
                (polar - 0.30) / 0.08,
                (focus.sum() - 60.0) / 35.0,
            ],
            dtype=np.float32,
        )
    )


def curvature(x):
    # A signed linear slope is already present. Allow favorable interactions
    # to saturate and extreme values to matter disproportionately.
    u = x - x.mean(0)
    scale = np.sqrt(0.04 + np.mean(u * u, axis=0))
    return np.concatenate(
        [np.abs(u), u * np.tanh(u / (scale * 2.0)), np.tanh(u / scale) * scale], axis=1
    )


def design(x, env, method):
    v = x[:, CONTEXT]
    if method == "facet":
        extra = (v[:, :, None] * env).reshape(len(x), -1)
    elif method == "curve":
        extra = curvature(x[:, :100])
    elif method == "ribbon":
        extra = np.column_stack(
            ((v[:, :, None] * env[:3]).reshape(len(x), -1), curvature(v[:, :40]))
        )
    else:
        raise ValueError("Unknown energy")
    if not extra.shape == (len(x), SCHEDULE[method]) or x.shape[1] != 373:
        raise ValueError("Unexpected energy dimension")
    return np.column_stack([x, extra])


def fit(t, root):
    rows, evidence = loom.data(t, root / "reach", False)
    env = {i: environment(chemistry.prepare(*t.inputs(i))) for i in t.ids}
    weights = {k: {} for k in range(1, 6)}
    for mode, extra in SCHEDULE.items():
        p = 373 + extra
        if p + 306 >= 1000:
            raise ValueError("Too many coefficients")

        def example(i):
            row = rows[i]
            x = cairn.reduce_pairs(row.x)
            return current.preference(row, design(x, env[i], mode), row.measured)

        for k, (g, b) in current.fold_equations(t, example, p).items():
            weights[k][mode] = solve_score((g, b[:, 1]), 0.03)
        print(mode, p + 306, "coefficients", flush=True)
    return weights, evidence


def predict(job):
    r, weights, prior, out = job
    system, xyz, x = pools.inputs(r)
    offset = r.heads[0][1]["poses"]
    env = environment(system)
    values = [x @ r.rank]
    for key in SCHEDULE:
        # Within-search statistics have the same meaning at fit and prediction.
        a = np.concatenate(
            [design(piece, env, key) for piece in (x[:offset], x[offset:])]
        )
        values.append(a @ weights[key])
    field = eddy.Field(system)
    guard = sluice.Clearance(system)
    result = []
    for scores in values:
        modes = ford.Modes.select(system, xyz, scores)
        mean = jade.choose(system, modes, "local")[2]
        proposed = field.step(mean, r.force, 1.0)
        result.append(wick.ease(system, guard.retract(proposed, 0.80), guard))
    if prior["id"] != r.key or not np.array_equal(
        result[0], read_case(r.root / "paired-ring", prior)["xyz"][0]
    ):
        raise ValueError("Different control")
    return course.save(guard, out, r.key, r.fold, np.stack(result))


def run(kit, root, out, workers):
    with Training(kit) as t:
        out.mkdir(exist_ok=False)
        requests, meta = pools.roster(t, root)
        weights, evidence = fit(t, root)
        if evidence["coordinates"] != meta["pools"]["reach"]["coordinates"]:
            raise ValueError("Different training set")
        saved = {
            str(k): dict(
                fit=digest(f),
                check=digest(c),
                models={n: w.tolist() for n, w in weights[k].items()},
            )
            for k, (f, c) in enumerate(t.folds, 1)
        }
        write(out / "models.json", saved)
        controls = read_jobs(root / "paired-ring")
        rows = run_jobs(
            [
                (r, weights[r.fold], p, out)
                for r, p in zip(requests, controls, strict=True)
            ],
            predict,
            out,
            workers,
        )
        if [r["id"] for r in rows] != t.ids:
            raise ValueError("Incomplete predictions")
        write(
            out / "manifest.json",
            dict(
                **meta,
                names=["jade", *SCHEDULE],
                source=sha(__file__),
                jobs_sha256=digest(rows),
                models=digest(saved),
                fit_inputs=evidence,
                counts={k: v + 679 for k, v in SCHEDULE.items()},
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=8)
    run(**vars(p.parse_args()))
