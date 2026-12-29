"""Generate two parallel orientation lists under the same strict exclusions.

A fitting example for protein fold A collected from B uses the intersection
of their two permissible sets. The only saved decision from a learned selector
is the fallback at inference. Training examples do not get a fallback.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree

from docking.keystone import dovetail, filament, truss
from docking.rapids import ford, sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet
from . import (
    azimuth,
    capsule,
    cassini,
    castor,
    constellation,
    horologe,
    kepler,
    libration,
    measure,
    nightfall,
    saros,
    titan,
)
from .samples import require


def overlap(keys):
    """Tanimoto similarity, with no credit for two empty contact sets."""
    ids = np.unique(np.concatenate(keys))
    matrix = np.zeros((len(keys), len(ids)))
    for i, row in enumerate(keys):
        matrix[i, np.searchsorted(ids, row)] = 1
    both = matrix @ matrix.T
    n = matrix.sum(1)
    return both / np.maximum(1.0, n[:, None] + n - both)


def relation(system, tree, xyz):
    d = ford.pair_distances(xyz, system.symmetry)
    tags = system.ligand[:, 3].astype(int)
    size = len(system.protein)
    rec = []
    chem = []
    for p in xyz:
        contacts = tree.query_ball_point(p, 4.5, workers=1)
        nearby = np.asarray([i for row in contacts for i in row], int)
        rec.append(nearby)
        chem.append(nearby + size * np.repeat(tags, [len(a) for a in contacts]))
    return np.stack((d, overlap(rec), overlap(chem)))


def describe(frame, args, columns, control):
    """Return absolute features so the two lists can share one origin."""
    modes, x, z, streams = args
    s = frame.system
    take = dovetail.regions(modes, 9)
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
    original = (
        filament.pick(data, frame.names, control, 5) if control is not None else -1
    )
    table = horologe.evidence(
        s, fixed, frame.guard, data, frame.potential, frame.beta, columns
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
    matrix = np.column_stack((np.arange(len(ids)) != 0, table, anchor[0], (q @ v)[0]))
    after = np.stack(
        [
            next(frame.potential.adjust(p, frame.beta, frame.guard, steps=1))
            for p in fixed
        ]
    )
    require(
        matrix.shape == (len(fixed), 358)
        and np.isfinite(after).all()
        and np.isfinite(matrix).all(),
        "Incomplete geometry",
    )
    return matrix, after, original


def source(t, base):
    raw, ctrl, params, coefs, proof = nightfall.read(t, base)
    all_columns = [v["model"]["columns"] for v in params.values()]
    require(
        all(c == all_columns[0] for c in all_columns) and len(all_columns[0]) == 83,
        "Different chemical descriptors",
    )
    book = load(base / "titan/manifest.json")
    require(
        book["source"]["training"] == t.provenance()
        and book["source"]["code"] == sha(titan.__file__)
        and book["frozen"] == digest(book["rows"])
        and len(raw) == len(book["rows"]),
        "Changed comparison",
    )
    links = azimuth.links(t, ctrl)
    return (raw, ctrl, all_columns[0], coefs, book["rows"], links), dict(
        training=t.provenance(),
        inputs=proof,
        control=digest(ctrl),
        flow=digest(book),
        source=sha(__file__),
        assignment=digest(links),
        implementation=saros.source(),
    )


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, raw, ctrl, cols, params, ref, links = _ctx
    row = raw[i]
    held = ctrl["member"][i]
    data = capsule.get(base / "orrery", row)
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    frame = cassini.Frame(
        s,
        s.native(),
        libration.Potential(s),
        eddy.Field(s),
        sluice.Clearance(s),
        None,
        None,
        None,
        None,
        list(dovetail.SIMPLE) + ctrl["terms"][357:593],
    )
    tree = cKDTree(s.protein[:, :3])
    points = data["xyz"]
    x = data["x"].T.copy()
    underlying = frame.potential.batch(points, False)[0].astype("f")
    primary = np.ascontiguousarray(x[:, truss.COLUMNS])
    require(
        row["fold"] == ref[i]["fold"] == held
        and np.array_equal(data["symmetry"], s.symmetry),
        "Inconsistent fold",
    )
    buf = {}
    expected = capsule.get(base / "titan", ref[i])
    count = 0
    check = 0
    error = 0.0
    original = []
    for k, pair in links[i]:
        self_check = k == held
        require(
            len(pair) == (1 if self_check else 2) and held in pair and k in pair,
            "Missing exclusion",
        )
        score, frame.force, frame.beta, second = params[pair]
        frame.rank = truss.expand(score)
        z = primary @ second[:609] + underlying @ second[609:]
        scores = np.stack((x @ frame.rank, z))
        saved = castor.sparse(points, x, data["counts"], scores)
        selector = ctrl["parameters"][str(k)]["selector"] if self_check else None
        views = [
            describe(frame, args, cols, selector)
            for args in saros.states(frame, second, [saved])
        ]
        a, b = views
        feats = np.concatenate([a[0], b[0]])
        xyz = np.concatenate([a[1], b[1]])
        if self_check:
            diff = b[0] - b[0][:1]
            error = max(
                float(abs(expected["x"] - diff).max()),
                float(abs(expected["xyz"] - b[1]).max()),
            )
            require(error < 1.0e-7 and ref[i]["original"] == b[2], "Control mismatch")
            check += len(xyz)
            original = [a[2], b[2]]
        else:
            require(a[2] == b[2] == -1, "Fallback cannot supply fitting features")
        count += len(xyz)
        prefix = str(k)
        buf[prefix + "x"] = feats
        buf[prefix + "xyz"] = xyz
        buf[prefix + "split"] = np.asarray(len(a[0]), np.int16)
        buf[prefix + "pair"] = relation(s, tree, xyz).astype("f")
    require(check > 0 and len(original) == 2, "Missing orientation")
    rec = capsule.put(out, i, **buf)
    return dict(
        **rec,
        fold=held,
        views=[u for u, _ in links[i]],
        check=check,
        positions=count,
        error=error,
        original=original,
        seconds=monotonic() - start,
    )


def run(kit, base, out, workers, resume=False, pilot=0):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        args, proof = source(t, base)
        total = pilot or len(t.ids)
        require(0 < total <= len(t.ids) and workers >= 1, "Bad sample size")
    _ctx = base, out, *args
    header = dict(source=proof, pilot=pilot)
    if resume:
        require(
            not (out / "manifest.json").exists() and load(out / "start.json") == header,
            "Changed job",
        )
    else:
        out.mkdir(exist_ok=False)
        (out / "complete").mkdir()
        write(out / "start.json", header)
    rows = {}
    for i in range(total):
        record = out / "complete" / f"{i:05d}.json"
        if record.exists():
            r = load(record)
            require(r["index"] == i, "Wrong row")
            capsule.get(out, r)
            rows[i] = r
        else:
            require(
                not capsule.filename(out, i).exists(), "Quarantine incomplete record"
            )
    jobs = [i for i in range(total) if i not in rows]
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for r in pool.map(one, jobs, chunksize=1):
            i = r["index"]
            write(out / "complete" / f"{i:05d}.json", r)
            rows[i] = r
            n = len(rows)
            if n in (1, 10, total) or n % 100 == 0:
                print(
                    n,
                    total,
                    sum(v["positions"] for v in rows.values()),
                    max(v["error"] for v in rows.values()),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    records = [rows[i] for i in range(total)]
    write(
        out / "manifest.json",
        dict(
            **header,
            rows=records,
            frozen=digest(records),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    args, proof = source(t, base)
    book = load(base / "twilight/manifest.json")
    rows = book["rows"]
    require(
        book["source"] == proof
        and book["frozen"] == digest(rows)
        and not book["pilot"]
        and [r["index"] for r in rows] == list(range(len(t.ids)))
        and [r["fold"] for r in rows] == args[1]["member"]
        and all(
            r["views"] == [k for k, _ in link] and r["error"] < 1.0e-7
            for r, link in zip(rows, args[-1], strict=True)
        ),
        "Altered joint lists",
    )
    return rows, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pilot", type=int, default=0)
    run(**vars(p.parse_args()))
