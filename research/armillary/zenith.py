"""Apply the final adjustment to every primary mode in each purged list."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from docking.rapids import sluice
from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import packet
from . import capsule, daybreak, escapement, gnomon, libration
from .samples import require


def source(t, base):
    s, rows, models, pairs, info = gnomon.source(t, base)
    ref, stamp = daybreak.check(t, base, base / "escapement")
    ctrl = load(base / "ephemeris/control.json")
    picks, _, proof = escapement.replay(t, base, ctrl)
    require(
        ref["selection"] == proof and gnomon.MODEL == "both.oriented",
        "Incorrect field or selector",
    )
    return (
        s,
        rows,
        models,
        pairs,
        picks,
        ref,
        dict(
            mapping=info,
            previous=stamp,
            code=sha(__file__),
            energy=libration.source(),
            nested=sha(gnomon.__file__),
            training=t.provenance(),
        ),
    )


def aligned(r, s, i, j):
    ix = np.flatnonzero((r["origin"] == 0) & (r["fold"] == s.fold[j]))
    ids = s.grid[j, :9]
    ids = ids[ids >= 0]
    require(
        s.case[j] == i
        and np.array_equal(s.raw[ids], r["raw"][ix])
        and 0 < len(ix) <= 9
        and np.array_equal(s.grid[j, : len(ix)], ids),
        "Misaligned shortlists",
    )
    return ids, ix


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, s, rows, models, pairs, picks, ref = _context
    r = capsule.get(base / "azimuth", rows[i])
    baseline = capsule.get(base / "escapement", ref["rows"][i])["xyz"]
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    guard = sluice.Clearance(system)
    f = libration.Potential(system)
    adjusted = []
    fit = []
    all_ids = []
    for j in np.flatnonzero(s.case == i):
        ids, ix = aligned(r, s, i, j)
        pair = pairs[j]
        beta = models[pair]
        arr = np.stack([next(f.adjust(x, beta, guard, steps=1)) for x in r["xyz"][ix]])
        if s.held[j]:
            require(
                len(pair) == 1 and np.array_equal(baseline[[1, 3, 5]], arr[picks[i]]),
                "Changed original or ring positions",
            )
        else:
            require(len(pair) == 2, "Training proposal saw its own block")
        adjusted.append(arr)
        fit.extend([not s.held[j]] * len(arr))
        all_ids.extend(ids)
    xyz = np.concatenate(adjusted)
    require(np.isfinite(xyz).all(), "Incorrect coordinates")
    record = capsule.put(
        out, i, xyz=xyz, fit=np.asarray(fit, dtype=bool), ids=np.array(all_ids)
    )
    return dict(
        **record,
        seconds=monotonic() - start,
        poses=len(xyz),
        train=int(sum(fit)),
        fold=rows[i]["held"],
    )


def run(kit, base, out, workers):
    global _context
    start = monotonic()
    with Training(kit) as t:
        s, rows, models, pairs, picks, ref, stamp = source(t, base)
    _context = base, out, s, rows, models, pairs, picks, ref
    out.mkdir(exist_ok=False)
    records = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, r in enumerate(pool.map(one, range(len(rows)), chunksize=4), 1):
            records.append(r)
            if i % 250 == 0 or i in (1, len(rows)):
                print(i, round(monotonic() - start, 1), flush=True)
    require(
        sum(r["poses"] for r in records) == (s.grid[:, :9] >= 0).sum(), "Lost modes"
    )
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            rows=records,
            frozen=digest(records),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    s, rows, models, pairs, _, _, stamp = source(t, base)
    meta = load(base / "zenith/manifest.json")
    records = meta["rows"]
    require(
        meta["source"] == stamp
        and meta["frozen"] == digest(records)
        and len(records) == len(t.ids)
        and all(
            r["index"] == i and r["fold"] == rows[i]["held"]
            for i, r in enumerate(records)
        ),
        "Unrecognized adjusted modes",
    )
    return s, records, models, pairs, digest(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
