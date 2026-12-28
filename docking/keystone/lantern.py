"""Run one box-only prediction from a small frozen coefficient file.

There is no dependency on the training kit or benchmark utilities. Inputs are
the receptor, one starting conformer of the query, and a box.
"""

import argparse
import json
from pathlib import Path
import numpy as np

from docking.rapids import cairn, ford, sluice, wick
from docking.tributary import chemistry, eddy, observables, output
from . import studio, folio, origami, canopy

SEARCH = {**studio.CONFIG, **canopy.CONFIG}

TRIPLE = ("first", "reach", "folio")


def decode(model):
    required = {"branches", "columns", "score", "force", "selector"}
    if set(model) not in (required, required | {"limit"}):
        raise ValueError("Expected search branches and a coefficient set")
    branches = tuple(model["branches"])
    if (
        not branches
        or len(set(branches)) != len(branches)
        or set(branches) - set(SEARCH)
    ):
        raise ValueError("Unknown or repeated search")
    cols = np.array(model["columns"])
    v = np.asarray(model["score"], float)
    motion = np.asarray(model["force"], float)
    if (
        cols.dtype.kind not in "iu"
        or cols.ndim != 1
        or not len(cols)
        or cols[0] < 0
        or cols[-1] >= 689
        or np.any(cols[1:] <= cols[:-1])
        or v.shape != cols.shape
        or motion.shape != (306,)
        or not np.isfinite(v).all()
        or not np.isfinite(motion).all()
    ):
        raise ValueError("Unrecognized projection or energy coefficients")
    width = 373 if cols[-1] < 373 else 609 if cols[-1] < 609 else 689
    score = np.zeros(width)
    score[cols] = v
    selector = model["selector"]
    if (
        not isinstance(selector, dict)
        or not all(np.isfinite(list(selector.values())))
        or len(v) + len(motion) + len(selector) > 2000
    ):
        raise ValueError("Wrong selector or parameter budget")
    if (
        width > 609 or any(k.startswith("witness.") for k in selector)
    ) and branches != TRIPLE:
        raise ValueError("Unmatched search protocol")
    if selector and (
        width != 609 or "switch" not in selector or model.get("limit") not in (5, 9)
    ):
        raise ValueError("Invalid second-stage score")
    if not selector and "limit" in model:
        raise ValueError("Orientation cap requires a selector")
    return branches, score, motion, selector


def shapes(system, branches):
    names = {SEARCH[b][0] for b in branches}
    if "spare" in names:
        return origami.choose(system)[0]
    xyz = {"input": system.ligand[:, :3]}
    if "folio" in names:
        xyz["folio"] = folio.choose(system)[0].ligand[:, :3]
    if "polish" in names:
        xyz["polish"] = origami.polished(system)[0]
    return xyz


def calculate(system, model):
    branches, rank, motion, selector = decode(model)
    cfg = {k: SEARCH[k] for k in branches}
    q = shapes(system, branches)
    if len(rank) == 373:
        xyz = []
        x = []
        for name, settings in cfg.values():
            s = origami.with_positions(system, q[name])
            p = s.native()
            raw = p.search(**settings)
            xyz.append(raw["xyz"])
            x.append(cairn.reduce_pairs(observables.measure(p, raw)[0]))
        xyz = np.concatenate(xyz)
        x = np.concatenate(x)
    else:
        xyz, x, _, raw = studio.candidates(system, q, cfg)
        origin = np.repeat(np.arange(len(cfg)), [len(a["xyz"]) for a in raw.values()])
        if len(rank) > 609:
            from . import chime

            _, added = chime.terms(system, xyz, origin, x[:, 0])
            x = np.column_stack((x, added))
    g = sluice.Clearance(system)
    f = eddy.Field(system)
    if selector:
        from . import tandem, dovetail, filament

        if any(k.startswith("witness.") for k in selector):
            poses, data, terms = tandem.table(
                system, system.native(), f, g, xyz, x, origin, rank, motion
            )
        else:
            poses, data, terms, _, _ = dovetail.table(
                system,
                system.native(),
                f,
                g,
                xyz,
                x,
                rank,
                motion,
                limit=model["limit"],
            )
        return poses[filament.pick(data, terms, selector, model["limit"])]
    modes = ford.Modes.select(system, xyz, x @ rank)
    winner = int(modes.expected(1.05, 2.5).argmax())
    x0 = modes.mean(system, winner, 1.25, 2.0)
    return wick.ease(system, g.retract(f.step(x0, motion, 1.0), 0.80), g)


def predict(inputs, model):
    system = chemistry.prepare(*inputs)
    xyz = calculate(system, model)
    return output.as_sdf(system.mol, xyz, engine="keystone")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("model", "protein", "query", "box", "out"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    content = predict(
        [q.read_bytes() for q in (a.protein, a.query, a.box)],
        json.loads(a.model.read_bytes()),
    )
    with a.out.open("x") as f:
        f.write(content)
