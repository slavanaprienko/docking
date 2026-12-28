"""Truss. Compact six-search score and orientation comparison.

Within an atom type, exposed and buried counts sum to the number of atoms,
which is fixed across the poses of a single query. Retain the buried count.
Five atom classes can never claim a polar match in the original contact score.
Use these 16 slots for the geometry of simultaneous polar contacts instead.
"""

import numpy as np
from . import graft, filament, trellis, studio, origami, canopy
from docking.tributary import chemistry, eddy, output
from docking.rapids import sluice

EXPOSED = tuple(119 + 12 * k for k in range(11))
BURIED = tuple(i - 7 for i in EXPOSED)
INACTIVE = (118, 130, 142, 226, 238)
CORE = tuple(i for i in range(609) if i not in EXPOSED + INACTIVE)
BRACE = tuple(range(641, 657))
COLUMNS = CORE + BRACE
CONFIG = {**{k: studio.CONFIG[k] for k in ("first", "reach", "folio")}, **canopy.CONFIG}


def schema(names):
    if (
        len(names) != 693
        or any(
            not names[e].endswith(".exposed")
            or names[e].removesuffix(".exposed") + ".buried" != names[b]
            for e, b in zip(EXPOSED, BURIED, strict=True)
        )
        or [names[i] for i in INACTIVE]
        != ["atom." + k + ".matched" for k in ("C", "ar", "Cp", "SP", "X")]
        or not all(names[j].startswith("brace.") for j in BRACE)
    ):
        raise ValueError("Inconsistent score terms")
    return [names[i] for i in COLUMNS]


def expand(weights):
    values = np.asarray(weights, dtype=float)
    if values.shape != (609,) or not np.isfinite(values).all():
        raise ValueError("Bad compact energy")
    rank = np.zeros(693)
    rank[list(COLUMNS)] = values
    return rank


def choose(system, xyz, x, score, force, selector):
    v = expand(score)
    force = np.asarray(force, float)
    if (
        force.shape != (306,)
        or not np.isfinite(force).all()
        or len(selector) != 84
        or not np.isfinite(list(selector.values())).all()
        or x.shape != (len(xyz), 693)
    ):
        raise ValueError("Expected a 999-coefficient model")
    positions, values, labels = graft.table(
        system,
        system.native(),
        eddy.Field(system),
        sluice.Clearance(system),
        xyz,
        x,
        v,
        force,
        limit=5,
    )
    if any(
        k.startswith(
            ("response_probe.", "placement.", "cage.", "chain.", "bond.", "brace.")
        )
        for k in selector
    ):
        raise ValueError("Unexpected selection channel")
    j = filament.pick(values, labels, selector, 5)
    return positions[j], j


def predict(protein, query, box, model):
    system = chemistry.prepare(protein, query, box)
    shapes, _ = origami.choose(system)
    xyz, x, names, _ = studio.candidates(system, shapes, CONFIG)
    terms, values = trellis.measure(system, xyz)
    columns = schema(names + terms)
    if set(model) != {"energy", "force", "selector"} or set(model["energy"]) != set(
        columns
    ):
        raise ValueError("Unexpected model schema")
    score = [model["energy"][key] for key in columns]
    point, _ = choose(
        system,
        xyz,
        np.column_stack((x, values)),
        score,
        model["force"],
        model["selector"],
    )
    return output.as_sdf(system.mol, point, engine="keystone")
