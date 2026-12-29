"""Apply the training-only task corrections with no task at prediction time.

All advancing energies in this comparison fit the original 609-dimensional
input space. Refuse a change in deployed features or motion model.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.keystone import truss
from docking.tributary import chemistry, eddy
from docking.rapids import sluice
from research.tributary.kit import Training, sha, digest, write, load
from research.tributary.sample import packet
from . import capsule, ephemeris, estuary, heliograph, solstice, sunline
from .samples import require


def setup(t, base):
    folder = base / "estuary"
    stamp = load(folder / "manifest.json")
    report = load(base / "estuary.json")
    rows, _, extra, matrices, names, counts, proof = estuary.read(
        t, base, base / "estuary-fit.json"
    )
    selected = sunline.advance(report["geometry"], counts)
    path = folder / "placements.npy"
    require(
        stamp["fit"] == proof
        and stamp["source"] == sha(estuary.__file__)
        and stamp["models"] == names
        and stamp["dimensions"] == counts
        and stamp["procedure"] == sha(heliograph.__file__)
        and stamp["choices"] == sha(path)
        and report["source"] == sha(estuary.__file__)
        and report["predictions"] == digest(stamp)
        and selected == report["selected"]
        and selected
        and all(counts[k] == 609 for k in selected),
        "Wrong energy selection",
    )
    order = np.load(path, allow_pickle=False)
    heliograph.valid(order, [r["poses"] for r in rows])
    ctrl = load(base / "ephemeris/control.json")
    ephemeris.verify(t, ctrl)
    return (
        (rows, extra, matrices, names, order, ctrl),
        ["reach", *selected],
        digest(report),
    )


def init(kit):
    global _t
    _t = packet(kit)


def transfer(
    system, context, raw, features, weights, names, selected, checks, terms, selector
):
    original, beta, force = weights
    z = sunline.energies(raw, features, weights)
    predictions = []
    choices = []
    for key in selected:
        j = names.index(key)
        e = original if j == 0 else beta[:609, j - 1]
        require(
            j == 0 or np.all(beta[609:, j - 1] == 0.0), "Cannot discard deployed terms"
        )
        xyz, k = solstice.propose(
            context,
            raw,
            z[:, j],
            truss.expand(e),
            force,
            "reach",
            terms,
            selector,
            checks[j],
        )
        predictions.append(xyz)
        choices.append(int(k))
    return np.vstack(predictions), choices


def one(i):
    start = monotonic()
    base, out, bundle, selected = _job
    rows, extra, models, names, order, ctrl = bundle
    row = rows[i]
    fold = row["fold"]
    raw = capsule.get(base / "orrery", row)
    features = capsule.get(base / "envelope", extra[i])["features"]
    sys = chemistry.prepare(*_t.inputs(_t.ids[i]))
    ctx = sys, sys.native(), eddy.Field(sys), sluice.Clearance(sys)
    selector = ctrl["parameters"][str(fold)]["selector"]
    xyz, choice = transfer(
        sys,
        ctx,
        raw,
        features,
        models[fold,],
        names,
        selected,
        order[i],
        ctrl["terms"],
        selector,
    )
    require(
        ephemeris.fingerprint(sys.mol, xyz[2]) == ctrl["expected"][i]
        and np.isfinite(xyz).all(),
        "Wrong baseline",
    )
    rec = capsule.put(out, i, xyz=xyz)
    return dict(
        **rec,
        fold=fold,
        positions=len(xyz),
        decision=choice,
        seconds=monotonic() - start,
    )


def run(kit, base, out, workers):
    global _job
    start = monotonic()
    with Training(kit) as t:
        bundle, selected, proof = setup(t, base)
    _job = base, out, bundle, selected
    ctrl = bundle[-1]
    models = {
        k + "." + stage: n
        for k in selected
        for stage, n in (("raw", 609), ("moved", 915), ("selected", 999))
    }
    out.mkdir(exist_ok=False)
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, r in enumerate(pool.map(one, range(len(bundle[0])), chunksize=4), 1):
            rows.append(r)
            if i in (1, len(bundle[0])) or i % 500 == 0:
                print(i, round(monotonic() - start, 2), flush=True)
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            report=proof,
            motion=sha(solstice.__file__),
            control=digest(ctrl),
            training=ctrl["data"],
            baseline="reach.selected",
            names=list(models),
            models=models,
            rows=rows,
            frozen=digest(rows),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
