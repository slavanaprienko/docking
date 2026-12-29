"""Seal the original Gemini block and the shared out-of-fold parameters.

Store the top 48 of either score and all score moments in their original
order. Reuse the archived six searches. Recompute both lists and the full
Truss prediction before accepting a block. No reference coordinates enter.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.keystone import dovetail, truss
from docking.rapids import sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, load, write, digest, sha
from research.tributary.sample import packet
from . import capsule, cassini, daybreak, enceladus, ephemeris, libration
from .samples import require


APHELION = ["agree.shell.whole.1", "smooth.shell.whole.1", "majority.shell.whole.1"]
WIDTH = 48


def lists(scores):
    require(
        scores.ndim == 2
        and scores.shape[0] == 2
        and scores.shape[1] >= WIDTH
        and np.isfinite(scores).all(),
        "Invalid score table",
    )
    return np.argsort(-scores, axis=1, kind="stable")[:, :WIDTH]


def sparse(xyz, x, counts, scores, expected=None):
    top = lists(scores)
    ids = np.unique(top)
    require(
        len(counts) == 6
        and min(counts) > 0
        and sum(counts) == len(xyz)
        and scores.shape[1] == len(xyz)
        and x.shape == (len(xyz), 693)
        and x.dtype == np.float32
        and xyz.dtype == np.float64
        and np.isfinite(xyz).all()
        and np.isfinite(x).all()
        and np.array_equal(ids[lists(scores[:, ids])], top),
        "Invalid sparse energy table",
    )
    if expected is not None:
        require(np.array_equal(top, expected[:, :WIDTH]), "Changed full ranking")
    return dict(xyz=xyz[ids], x=x[ids].T.copy(), counts=counts, scores=scores, ids=ids)


def make(s, k, ctrl, params):
    fit = params[str(k)]
    rank = truss.expand(ctrl["parameters"][str(k)]["score"])
    force = np.array(ctrl["parameters"][str(k)]["force"])
    prior = np.array(fit["model"]["selector"])
    teacher = np.array(fit["teacher"])
    reduced = {key: np.array(w) for key, w in fit["small"].items()}
    require(
        fit["fit"] == ctrl["parameters"][str(k)]["fit"]
        and len(fit["beta"]) == 1944
        and len(fit["second"]) == 2553
        and prior.shape == (330,)
        and teacher.shape == (358,)
        and len(fit["kepler"]) == 358,
        "Changed coefficients",
    )
    frame = cassini.Frame(
        s,
        s.native(),
        libration.Potential(s),
        eddy.Field(s),
        sluice.Clearance(s),
        rank,
        force,
        np.array(fit["beta"]),
        fit["model"],
        list(dovetail.SIMPLE) + ctrl["terms"][357:593],
    )
    return (
        frame,
        np.asarray(fit["second"]),
        (prior, teacher, reduced),
        np.array(fit["kepler"]),
    )


def prepare(t, base):
    raw, expected, _, ctrl, params, _, source = cassini.source(t, base)
    old, control = daybreak.check(t, base, base / "cassini")
    other, checked = daybreak.check(t, base, base / "aphelion")
    heads, stamp = enceladus.read(t, base)
    kepler = load(base / "kepler.json")["models"]["learned.start.5.first"]["weights"]
    parameters = {}
    for k, (train, _) in enumerate(t.folds, 1):
        _, _, beta, model, alt = params[k]
        prior, teacher, small = heads[k]
        last = kepler[str(k)]
        require(
            last["train"] == digest(train) and np.array_equal(prior, model["selector"]),
            "Inconsistent training exclusions",
        )
        parameters[str(k)] = dict(
            fit=digest(train),
            beta=beta.tolist(),
            model=model,
            second=alt.tolist(),
            teacher=teacher.tolist(),
            small={m: a.tolist() for m, a in small.items()},
            kepler=last["beta"],
        )
    require(old["provenance"] == source, "Wrong original control")
    proof = dict(
        training=t.provenance(),
        source=sha(__file__),
        control=digest(ctrl),
        earlier=source,
        checks=[control, checked, stamp],
        parameters=parameters,
        weights=digest(parameters),
    )
    return (
        ctrl,
        parameters,
        raw,
        expected,
        old["rows"],
        old["names"].index("flow.alt"),
        other["rows"],
        [other["names"].index(m) for m in APHELION],
    ), proof


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, ctrl, params, raw, expected, previous, flow, other, ap = _ctx
    row = raw[i]
    k = ctrl["member"][i]
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    frame, second, _, _ = make(s, k, ctrl, params)
    dat = capsule.get(base / "orrery", row)
    x = dat["x"].T.copy()
    xyz = dat["xyz"]
    scores = np.stack(cassini.all_scores(frame, xyz, x, second))
    cache = sparse(xyz, x, dat["counts"], scores, expected[i])
    m = ctrl["parameters"][str(k)]
    point, j = truss.choose(s, xyz, x, m["score"], m["force"], m["selector"])
    ref = capsule.get(base / "cassini", previous[i])["xyz"][[0, flow]]
    old = capsule.get(base / "aphelion", other[i])["xyz"][ap]
    require(
        row["fold"] == k
        and row["poses"] == len(xyz)
        and row["pick"] == j
        and row["first"]
        == ctrl["expected"][i]
        == ephemeris.fingerprint(s.mol, point)
        == ephemeris.fingerprint(s.mol, ref[0])
        and row["reach"] == ctrl["reach"][i]
        and np.array_equal(s.symmetry, dat["symmetry"]),
        "Different control",
    )
    stats = capsule.put(out, i, **cache, control=np.concatenate([ref, old]))
    return dict(
        **stats,
        fold=k,
        retained=len(cache["ids"]),
        poses=len(xyz),
        seconds=monotonic() - start,
    )


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        args, proof = prepare(t, base)
        size = len(t.ids)
    out.mkdir(exist_ok=False)
    write(out / "shared.json", proof)
    _ctx = base, out, *args
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for n, r in enumerate(pool.map(one, range(size), chunksize=3), 1):
            rows.append(r)
            if n in (1, 10, size) or n % 250 == 0:
                print(
                    n,
                    size,
                    sum(m["retained"] for m in rows),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    write(
        out / "manifest.json",
        dict(
            shared=digest(proof),
            rows=rows,
            frozen=digest(rows),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def weights(t, base):
    ctrl = load(base / "ephemeris/control.json")
    ephemeris.verify(t, ctrl)
    proof = load(base / "castor/shared.json")
    require(
        proof["training"] == t.provenance()
        and proof["source"] == sha(__file__)
        and proof["control"] == digest(ctrl)
        and proof["weights"] == digest(proof["parameters"])
        and all(
            proof["parameters"][str(k)]["fit"] == digest(train)
            for k, (train, _) in enumerate(t.folds, 1)
        ),
        "Changed shared parameters",
    )
    return ctrl, proof["parameters"], digest(proof)


def read(t, base):
    ctrl, params, seal = weights(t, base)
    book = load(base / "castor/manifest.json")
    rows = book["rows"]
    require(
        book["shared"] == seal
        and book["frozen"] == digest(rows)
        and [r["index"] for r in rows] == list(range(len(t.ids)))
        and [r["fold"] for r in rows] == ctrl["member"],
        "Changed original block",
    )
    return ctrl, params, rows, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for item in ("kit", "base", "out"):
        p.add_argument(item, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
