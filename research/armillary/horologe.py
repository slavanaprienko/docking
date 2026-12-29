"""Standalone training-fold prediction, with no cached poses or other queries.

The caller supplies a single fold's weights. This entry point has exactly
three molecular inputs. All optional voting measurements are derived here.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from docking.keystone import truss, origami, studio, trellis, graft, filament
from docking.rapids import sluice
from docking.tributary import chemistry, eddy, output


def decide(value, previous, margin):
    if (
        value.ndim != 1
        or not np.isfinite(value).all()
        or not 0 <= previous < len(value)
    ):
        raise ValueError("Incomplete choice")
    j = int(value.argmax())
    return j if value[j] > value[previous] + margin else previous


def prepare(system, origin, n):
    """Run the same six searches and initial pose corrections as Truss."""
    shapes, _ = origami.choose(system)
    xyz, x, names, pools = studio.candidates(system, shapes, truss.CONFIG)
    terms, values = trellis.measure(system, xyz)
    schema = truss.schema(names + terms)
    if set(origin["energy"]) != set(schema) or tuple(pools) != tuple(truss.CONFIG):
        raise ValueError("Different energy or search budget")
    weight = truss.expand([origin["energy"][k] for k in schema])
    matrix = np.column_stack((x, values))
    guard = sluice.Clearance(system)
    poses, data, fields = graft.table(
        system,
        system.native(),
        eddy.Field(system),
        guard,
        xyz,
        matrix,
        weight,
        np.asarray(origin["force"], float),
        limit=n,
    )
    previous = filament.pick(data, fields, origin["selector"], 5)
    counts = np.array([len(r["xyz"]) for r in pools.values()])
    return poses, data, previous, guard, (xyz, matrix, weight, counts)


def evidence(system, poses, guard, data, potential, motion, cols):
    from . import sundog, gnomon

    rings = sundog.measure(system, poses)[0][:, sundog.columns()["rings"]]
    groups = gnomon.masks(system)
    delta = [gnomon.measure(potential, p, motion, guard, groups) for p in poses]
    x = np.column_stack((data[:, cols], rings, delta)).astype("f")
    if x.shape != (len(poses), 329) or not np.isfinite(x).all():
        raise ValueError("Unexpected selector observations")
    return x


def vote(system, n, potential, motion, raw, x, beta, method):
    from . import azimuth, constellation, kepler

    xyz, matrix, rank, counts = raw
    modes, take, _ = azimuth.pick(system, xyz, matrix @ rank, n)
    features = constellation.observe(
        modes,
        matrix,
        rank,
        np.repeat(np.arange(6), counts),
        potential.batch(modes.points, False)[0],
        motion,
    )
    if len(take) != len(x):
        raise ValueError("Changed shortlist")
    support, q, terms = kepler.factors(
        features[None].astype("f").astype(float),
        modes.d2[None, take].astype("f").astype(float),
        take[None],
        method,
    )
    direct = np.column_stack((x, support[0]))
    if method == "mean":
        direct = np.column_stack((direct, (q @ terms)[0]))
    end = 1 + direct.shape[1]
    value = direct @ beta[1:end]
    if method == "learned":
        value += kepler.perturb(terms, q, beta[end:])[0][0]
    return value


def predict(inputs, model):
    if model["method"] == "truss":
        return truss.predict(*inputs, model["base"])
    from . import libration

    n = model["limit"]
    beta = np.array(model["selector"], float)
    motion = np.array(model["field"], float)
    method = model["method"]
    if not (
        method in ("direct", "learned", "mean")
        and n in (5, 9)
        and beta.shape == ((330 if method == "direct" else 358),)
        and motion.shape == (libration.WIDTH,)
        and 999 + len(motion) + len(beta) == model["count"] <= 4096
        and np.isfinite(beta).all()
        and np.isfinite(motion).all()
        and model["margin"] in (0.5, 1.25)
    ):
        raise ValueError("Unknown model")
    system = chemistry.prepare(*inputs)
    poses, data, old, guard, raw = prepare(system, model["base"], n)
    potential = libration.Potential(system)
    x = evidence(system, poses, guard, data, potential, motion, model["columns"])
    if method == "direct":
        value = x @ beta[1:]
    else:
        value = vote(system, n, potential, motion, raw, x, beta, method)
    value -= value[0]
    value[1:] += beta[0]
    j = decide(value, old, model["margin"])
    xyz = next(potential.adjust(poses[j], motion, guard, steps=1))
    return output.as_sdf(system.mol, xyz, engine="keystone")


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("model", "protein", "query", "box", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    model = json.loads(args.model.read_bytes())
    sdf = predict(
        (args.protein.read_bytes(), args.query.read_bytes(), args.box.read_bytes()),
        model,
    )
    with args.out.open("xb") as f:
        f.write(sdf.encode())


if __name__ == "__main__":
    main()
