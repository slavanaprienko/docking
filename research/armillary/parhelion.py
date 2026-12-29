"""Parhelion. Describe atoms on two nested lists without experimental targets."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import packet
from . import polaris, capsule, _parhelion
from .samples import require

SLOTS = np.r_[0:9, 18:27]
TYPES = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 11, 12, 6, 4, 10], np.uint8)
WIDTH = 128
GROUPS = 13
FILES = {"xyz": ("d", 3), "atom": ("B", 1), "env": ("f", WIDTH)}


def inputs(t, base):
    s, _, deep, old = polaris.study(t, base, features=False)
    manifest = load(base / "azimuth/manifest.json")
    lanes = s.grid[:, SLOTS]
    j = old.row[:, 9]
    nq = old.offset[j + 1] - old.offset[j]
    require(
        (j >= 0).all()
        and np.min(nq) >= 3
        and np.max(nq) <= 160
        and np.array_equal(nq, nq[s.check][s.case]),
        "Atom count mismatch",
    )
    offsets = np.cumsum(np.r_[0, nq * (lanes >= 0).sum(1)], dtype=np.int64)
    source = dict(
        data=s.header,
        table=digest(manifest),
        code=sha(__file__),
        engine=sha(chemistry.__file__),
        predictor=sha(Path(__file__).with_suffix(".cpp")),
        length=int(offsets[-1]),
    )
    return s, deep, old, lanes, nq, offsets, manifest["rows"], source


def maps(folder, size, mode):
    out = {}
    for key, (kind, n) in FILES.items():
        p = folder / (key + ".npy")
        shape = (size, n)
        data = np.lib.format.open_memmap(p, mode=mode, dtype=kind, shape=shape)
        require(data.dtype == np.dtype(kind) and data.shape == shape, "Bad atom table")
        out[key] = data
    return out


def init(kit):
    global _t
    _t = packet(kit)


def aligned(h, s, old, rec):
    xyz = rec["xyz"][(rec["fold"] == s.fold[h]) & (rec["origin"] == 0)]
    poses = old.coords(h)
    first = int((old.row[h, :9] >= 0).sum())
    stop = first + int((old.row[h, 9:18] >= 0).sum())
    require(
        len(poses) == stop + int(s.held[h])
        and len(xyz) == int((s.grid[h, :9] >= 0).sum()),
        "Missing placement",
    )
    if s.held[h]:
        require(np.array_equal(xyz[s.choice[h]], poses[-1]), "Control does not match")
    return np.concatenate((xyz, poses[first:stop]))


def observe(i):
    s, old, off, base, rows, buf = _context
    entry = capsule.get(base / "azimuth", rows[i])
    sys = chemistry.prepare(*_t.inputs(_t.ids[i]))
    idx = np.flatnonzero(s.case == i)
    require(np.array_equal(idx, np.arange(idx[0], idx[-1] + 1)), "Noncontiguous lists")
    poses = np.concatenate([aligned(h, s, old, entry) for h in idx])
    size = len(sys.ligand)
    region = slice(off[idx[0]], off[idx[-1] + 1])
    require(
        poses.shape == (len(poses), size, 3)
        and region.stop - region.start == len(poses) * size,
        "Wrong atom order",
    )
    values = _parhelion.measure(sys.protein, sys.ligand, sys.edges, poses)
    require(
        values.shape == (len(poses), size, WIDTH) and np.isfinite(values).all(),
        "Bad neighborhood",
    )
    buf["xyz"][region] = poses.reshape(-1, 3)
    buf["env"][region] = values.reshape(-1, WIDTH)
    buf["atom"][region] = np.tile(TYPES[sys.ligand[:, 3].astype(int)], len(poses))[
        :, None
    ]
    return len(poses), len(poses) * size


def run(kit, base, out, workers):
    global _context
    start = monotonic()
    with Training(kit) as t:
        s, _, old, lanes, _, off, records, source = inputs(t, base)
    out.mkdir(exist_ok=False)
    buf = maps(out, source["length"], "w+")
    _context = (s, old, off, base, records, buf)
    atoms = poses = 0
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, (length, count) in enumerate(
            pool.map(observe, range(len(records)), chunksize=4), 1
        ):
            atoms += count
            poses += length
            if i == 1 or i % 250 == 0 or i == len(records):
                print(i, poses, atoms, round(monotonic() - start, 1), flush=True)
    require(atoms == off[-1] and poses == (lanes >= 0).sum(), "Omitted cases")
    for v in buf.values():
        v.flush()
    write(
        out / "manifest.json",
        dict(
            source=source,
            files={k: sha(out / (k + ".npy")) for k in FILES},
            poses=poses,
            atoms=atoms,
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    folder = base / "parhelion"
    s, _, _, lanes, nq, off, _, source = inputs(t, base)
    book = load(folder / "manifest.json")
    require(
        book["source"] == source
        and book["atoms"] == off[-1]
        and book["poses"] == (lanes >= 0).sum(),
        "Changed atom inputs",
    )
    require(
        all(sha(folder / (k + ".npy")) == book["files"][k] for k in FILES),
        "Corrupt environments",
    )
    return s, lanes, nq, off, maps(folder, source["length"], "r"), digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for f in ("kit", "base", "out"):
        p.add_argument(f, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
