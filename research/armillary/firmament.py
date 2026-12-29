"""Unlabeled physical measurements on all six raw placement lists.

Write rows in the original training order. Work proceeds on authenticated
cases only, so a long search replay and these measurements can overlap.
Never open the pose labels from this process.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import packet
from research.keystone import truss as compact
from . import capsule, orrery, sextant, measure
from .samples import require


RADIAL = 1404
SHELL = 208
PEAKS = 80
DEFINITIONS = dict(core=("f", 609), extra=("e", RADIAL + SHELL + PEAKS), runs=("i", 6))


def source():
    return dict(
        code=sha(__file__),
        features=measure.source(),
        map=sextant.source(),
        trim=sha(compact.__file__),
    )


def inputs(t, base):
    ctrl = load(base / "ephemeris/control.json")
    rows, stamp = orrery.checked(t, base / "orrery", ctrl)
    offsets = np.cumsum([0] + [r["poses"] for r in rows])
    return (
        rows,
        offsets,
        dict(
            code=source(), control=stamp, data=t.provenance(), length=int(offsets[-1])
        ),
    )


def features(s, poses):
    """Work in small groups for bounded scratch memory. The terms describe individual poses."""
    dim = len(poses)
    out = np.empty((dim, RADIAL + SHELL + PEAKS), np.float32)
    sites = sextant._sextant.scan(s.protein, s.box)
    for start in range(0, dim, 48):
        coords = poses[start : start + 48]
        radial, local, _ = measure.measure(s, coords)
        out[start : start + len(coords), :RADIAL] = radial
        out[start : start + len(coords), RADIAL : RADIAL + SHELL] = local
    out[:, RADIAL + SHELL :] = sextant._sextant.match(sites, s.ligand, poses)[0]
    require(
        np.isfinite(out).all() and np.max(np.abs(out)) <= 65504, "Feature out of range"
    )
    return out


def init(kit):
    global _t
    _t = packet(kit)


def record(arrays, i, span):
    h = sha256()
    for k, data in arrays.items():
        v = data[i] if k == "runs" else data[span]
        h.update(np.ascontiguousarray(v).view("u1"))
    return h.hexdigest()


def one(i):
    start = monotonic()
    rows, offsets, folder, buf = _context
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    data = capsule.get(folder, rows[i])
    span = slice(offsets[i], offsets[i + 1])
    require(
        np.array_equal(data["symmetry"], s.symmetry)
        and data["counts"].shape == (6,)
        and sum(data["counts"]) == rows[i]["poses"],
        "Misaligned archive",
    )
    buf["core"][span] = compact.project(data["x"].T.copy())
    buf["runs"][i] = data["counts"]
    buf["extra"][span] = features(s, data["xyz"])
    return dict(index=i, values=record(buf, i, span), seconds=monotonic() - start)


def views(root, meta, n, mode):
    maps = {}
    for name, (dt, m) in DEFINITIONS.items():
        size = (n if name == "runs" else meta["length"], m)
        path = root / (name + ".npy")
        v = np.lib.format.open_memmap(path, mode=mode, dtype=dt, shape=size)
        require(v.dtype == np.dtype(dt) and v.shape == size, "Changed placement table")
        maps[name] = v
    return maps


def run(kit, base, out, workers, replay=None):
    global _context
    with Training(kit) as t:
        rows, offsets, meta = inputs(t, base)
    if replay:
        folder = replay
        with (replay / "progress.jsonl").open() as f:
            staged = [json.loads(v) for v in f if v.endswith("\n")]
        require(
            all(r["sha256"] == rows[r["index"]]["sha256"] for r in staged),
            "Replay is different",
        )
        jobs = {r["index"] for r in staged}
    else:
        folder = base / "orrery"
        jobs = set(range(len(rows)))
    require(not (out / "manifest.json").exists(), "Already complete")
    new = not out.exists()
    out.mkdir(exist_ok=True)
    log = out / "progress.jsonl"
    if new:
        write(out / "setup.json", meta)
        log.touch(exist_ok=False)
    else:
        require(load(out / "setup.json") == meta, "Interrupted a different run")
    buf = views(out, meta, len(rows), "w+" if new else "r+")
    _context = rows, offsets, folder, buf
    with log.open() as f:
        seen = {q["index"]: q for q in map(json.loads, f)}
    require(
        all(0 <= i < len(rows) and len(r["values"]) == 64 for i, r in seen.items()),
        "Bad prior rows",
    )
    queue = sorted(jobs - set(seen), key=lambda i: -rows[i]["seconds"])
    start = monotonic()
    print("Before", len(seen), "pending", len(queue), flush=True)
    if queue:
        with (
            log.open("a") as dest,
            ProcessPoolExecutor(
                workers,
                initializer=init,
                initargs=(kit,),
                mp_context=mp.get_context("fork"),
            ) as pool,
        ):
            for f in as_completed([pool.submit(one, i) for i in queue]):
                row = f.result()
                seen[row["index"]] = row
                dest.write(json.dumps(row, allow_nan=False) + "\n")
                dest.flush()
                if len(seen) % 100 == 0:
                    print(len(seen), round(monotonic() - start, 1), flush=True)
    for a in buf.values():
        a.flush()
    print("After", len(seen), round(monotonic() - start, 1), flush=True)
    if len(seen) == len(rows):
        # Check each row on disk again, including all previously staged work.
        for i in range(len(rows)):
            require(
                record(buf, i, slice(offsets[i], offsets[i + 1])) == seen[i]["values"],
                "Interrupted write",
            )
        write(
            out / "manifest.json",
            dict(
                source=meta,
                rows=digest([seen[i]["values"] for i in range(len(rows))]),
                files={k: sha(out / (k + ".npy")) for k in buf},
            ),
        )


def read(t, base, validate=True):
    root = base / "firmament"
    stamp = load(root / "manifest.json")
    rows, offsets, meta = inputs(t, base)
    require(stamp["source"] == meta, "Different raw terms")
    if validate:
        require(
            all(sha(root / (k + ".npy")) == stamp["files"][k] for k in DEFINITIONS),
            "Altered raw terms",
        )
    maps = views(root, meta, len(rows), "r")
    require(
        np.all(maps["runs"] > 0)
        and np.array_equal(maps["runs"].sum(1), np.diff(offsets)),
        "Mismatched placement count",
    )
    return maps, offsets, digest(stamp)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--replay", type=Path)
    run(**vars(p.parse_args()))
