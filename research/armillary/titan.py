"""Reconstruct nine orientations after moving and rescoring the initial votes."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np

from docking.keystone import dovetail, filament
from docking.rapids import ford, sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet
from . import (
    azimuth,
    capsule,
    cassini,
    constellation,
    daybreak,
    ephemeris,
    horologe,
    kepler,
    libration,
    measure,
)
from .samples import require

CONTROL = "flow.alt"


def flow(frame, points, design, counts, secondary, expected=None):
    """Use one field to move a union of placements and to vote after motion."""
    a, b = cassini.all_scores(frame, points, design, secondary)
    first = ford.Modes.select(frame.system, points, a).indices
    second = ford.Modes.select(frame.system, points, b).indices
    if expected is not None:
        require(
            np.array_equal(first, expected[0, :48])
            and np.array_equal(second, expected[1, :48]),
            "Different initial selections",
        )
    ids = np.union1d(first, second)
    xyz, x = cassini.move(frame, points[ids], design[ids])
    z, alt = cassini.all_scores(frame, xyz, x, secondary)
    p = cassini.distribution(alt, max(0.05, np.std(b)))
    modes = cassini.weighted(xyz, p, frame.system.symmetry)
    streams = np.repeat(np.arange(6), counts)[ids]
    return modes, x, z, streams


def features(frame, modes, x, z, streams, limit=9):
    """Supply the same physical observations used to train the original selectors."""
    s = frame.system
    take = dovetail.regions(modes, limit)
    ids = modes.indices[take]
    _, moved, safe, fixed = dovetail.placements(
        s, frame.field, frame.guard, modes, take, frame.force
    )
    current = measure.empirical(s, frame.pocket, fixed)
    corrected = z[ids] + (current - x[ids])[:, azimuth.KEEP] @ frame.rank[azimuth.KEEP]
    delta = np.stack([frame.field.step(a, frame.force, 1.0) for a in fixed])
    data = np.column_stack(
        (
            azimuth.diagnostics(modes, take, x, ids, z),
            corrected,
            np.linalg.norm(safe - moved, axis=2).max(1),
            [frame.guard.gap(a) for a in fixed],
            dovetail.rms(delta - fixed),
            dovetail.rms(fixed - modes.points[take]),
            current[:, 373:609],
        )
    ).astype("f")
    original = filament.pick(data, frame.names, frame.fitted["base"]["selector"], 5)
    table = horologe.evidence(
        s,
        fixed,
        frame.guard,
        data,
        frame.potential,
        frame.beta,
        frame.fitted["columns"],
    )
    votes = constellation.observe(
        modes,
        x,
        frame.rank,
        streams,
        frame.potential.batch(modes.points, False)[0],
        frame.beta,
    )
    anchor, q, v = kepler.factors(
        votes[None].astype("f").astype(float),
        modes.d2[None, take].astype("f").astype(float),
        take[None],
        "mean",
    )
    features = np.column_stack((table, anchor[0], (q @ v)[0]))
    features -= features[:1].copy()
    start = np.ones(len(ids))
    start[0] = 0.0
    matrix = np.column_stack((start, features))
    after = np.stack(
        [
            next(frame.potential.adjust(p, frame.beta, frame.guard, steps=1))
            for p in fixed
        ]
    )
    beta = np.asarray(frame.fitted["selector"])
    choice = horologe.decide(matrix[:5, :330] @ beta, original, frame.fitted["margin"])
    require(
        matrix.shape == (len(fixed), 358)
        and np.isfinite(matrix).all()
        and np.isfinite(after).all()
        and choice < 5,
        "Missing or incorrect evidence",
    )
    return original, choice, matrix, after


def setup(t, base):
    raw, expected, rows, ctrl, params, _, stamp = cassini.source(t, base)
    previous, mark = daybreak.check(t, base, base / "cassini")
    require(
        previous["provenance"] == stamp and previous["models"][CONTROL] == 3883,
        "Changed proposal source",
    )
    return (
        raw,
        expected,
        ctrl,
        params,
        previous["rows"],
        previous["names"].index(CONTROL),
    ), dict(
        parent=mark,
        code=sha(__file__),
        vote=sha(constellation.__file__),
        solver=sha(kepler.__file__),
        challenge=CONTROL,
        training=t.provenance(),
        original=stamp,
    )


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, raw, expected, ctrl, params, prior, ix = _ctx
    row = raw[i]
    k = row["fold"]
    rank, force, beta, model, secondary = params[k]
    data = capsule.get(base / "orrery", row)
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    frame = cassini.Frame(
        s,
        s.native(),
        libration.Potential(s),
        eddy.Field(s),
        sluice.Clearance(s),
        rank,
        force,
        beta,
        model,
        list(dovetail.SIMPLE) + ctrl["terms"][357:593],
    )
    require(
        np.array_equal(data["symmetry"], s.symmetry) and prior[i]["fold"] == k,
        "Mismatched inputs",
    )
    args = flow(
        frame, data["xyz"], data["x"].T.copy(), data["counts"], secondary, expected[i]
    )
    fallback, pick, design, poses = features(frame, *args)
    ref = capsule.get(base / "cassini", prior[i])["xyz"][ix]
    error = float(abs(poses[pick] - ref).max())
    require(
        ephemeris.fingerprint(s.mol, poses[pick]) == ephemeris.fingerprint(s.mol, ref)
        and error < 1.0e-9,
        f"Changed Cassini prediction at {i}: {error}",
    )
    result = capsule.put(out, i, xyz=poses, x=design)
    return dict(
        **result,
        fold=k,
        original=int(fallback),
        choice=int(pick),
        poses=len(poses),
        error=error,
        seconds=monotonic() - start,
    )


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        inputs, proof = setup(t, base)
        n = len(t.ids)
    _ctx = base, out, *inputs
    out.mkdir(exist_ok=False)
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for j, r in enumerate(pool.map(one, range(n), chunksize=3), 1):
            rows.append(r)
            if j % 250 == 0 or j in (1, n):
                print(
                    j,
                    n,
                    sum(r["poses"] for r in rows),
                    max(r["error"] for r in rows),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    write(
        out / "manifest.json",
        dict(
            source=proof,
            worker_count=workers,
            rows=rows,
            frozen=digest(rows),
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    inputs, source = setup(t, base)
    book = load(base / "titan/manifest.json")
    rows = book["rows"]
    require(
        book["source"] == source
        and digest(rows) == book["frozen"]
        and len(rows) == len(t.ids)
        and all(
            r["index"] == i
            and r["fold"] == inputs[0][i]["fold"]
            and r["error"] < 1.0e-9
            and 0 <= r["choice"] < min(5, r["poses"])
            for i, r in enumerate(rows)
        ),
        "Unverified flow",
    )
    return rows, inputs, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
