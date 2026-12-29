"""Polaris. Align two-, three- and six-search lists inside both exclusions.

Columns 0..8 are from the six-search score, 9..17 from the three-search
surface fit, and 18..26 from Jade. Never include a published check winner
as a proposal in a second-stage fitting list.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from docking.keystone import truss
from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import packet
from . import samples, sundial, chronicle, capsule, azimuth, measure, sextant, gloaming
from .samples import require

EXPERTS = ("reach", "surface", "jade")
BASE = (
    609 + 609 + 373 + 3 * 306
)  # Conservatively count even identical motion fits three times.
MAIN = 13
WEIGHTED = 39
SITES = 80
TOTAL = MAIN + WEIGHTED + SITES + 693 + 208 + 1404


def source():
    return dict(
        module=sha(__file__),
        measure=measure.source(),
        sites=sextant.source(),
        assembly=sha(chronicle.__file__),
        first=azimuth.source(),
    )


def align(s, old):
    require(
        np.array_equal(s.case, old.case)
        and np.array_equal(s.fold, old.fold)
        and np.array_equal(s.held, old.outer)
        and np.array_equal(s.weight, old.weight),
        "Misaligned purged records",
    )
    arrays = np.concatenate((s.grid[:, :9], old.row[:, :18]), axis=1)
    valid = arrays >= 0
    grid = np.full(arrays.shape, -1, np.int32)
    grid[valid] = np.arange(int(valid.sum()))
    require(
        valid[:, [0, 9, 18]].all() and np.all(s.choice[s.check] < 5), "Missing a search"
    )
    return grid


def transfer(s, old, grid, current, other):
    require(
        len(current) == len(s.d) and len(other) == len(old.distance),
        "Incorrect pose labels",
    )
    y = np.empty(int((grid >= 0).sum()), current.dtype)
    for lane, idx, v in (
        (grid[:, :9], s.grid[:, :9], current),
        (grid[:, 9:], old.row[:, :18], other),
    ):
        active = idx >= 0
        require(np.array_equal(active, lane >= 0), "Source grid mismatch")
        y[lane[active]] = v[idx[active]]
    return y


def component(table):
    a = truss.expand(table["reach"])
    b = np.r_[table["surface"], np.zeros(84)]
    c = np.r_[table["jade"], np.zeros(320)]
    matrices = []
    for w in (a, b, c):
        # Partition the same observed pose into physical contributions. Do
        # not reconstruct search paths for another search's prediction.
        vec = np.zeros((693, 13))
        v = np.zeros(693)
        v[azimuth.KEEP] = w[azimuth.KEEP]
        vec[:, 0] = v
        for j, (low, high) in enumerate(
            zip(azimuth.COMPONENTS, azimuth.COMPONENTS[1:]), 1
        ):
            vec[low:high, j] = v[low:high]
        matrices.append(vec)
    mat = np.column_stack(matrices)
    require(
        mat.shape == (693, WEIGHTED) and np.isfinite(mat).all(), "Bad initial weights"
    )
    return mat


def init(kit):
    global _kit
    _kit = packet(kit)


def describe(i):
    s, old, grid, root, rows, assignment, weights, x, geom = _data
    rec = capsule.get(root, rows[i])
    sys = chemistry.prepare(*_kit.inputs(_kit.ids[i]))
    pocket = sys.native()
    sites = sextant._sextant.scan(sys.protein, sys.box)
    blocks = np.flatnonzero(s.case == i)
    for h in blocks:
        idx = np.flatnonzero(grid[h] >= 0)
        o = grid[h, idx]
        rr = s.grid[h, :9]
        rr = rr[rr >= 0]
        alts = old.row[h, :18]
        alts = alts[alts >= 0]
        z = rec["xyz"][(rec["fold"] == s.fold[h]) & (rec["origin"] == 0)]
        from_old = old.coords(h)
        require(
            len(from_old) == len(alts) + int(s.held[h]) and len(z) == len(rr),
            "Wrong expert list length",
        )
        if s.held[h]:
            require(
                np.array_equal(z[s.choice[h]], from_old[-1]), "Mismatched Truss control"
            )
        coords = np.concatenate((z, from_old[: len(alts)]))
        main = np.vstack((s.x[rr, :MAIN], old.common[alts]))
        raw = measure.empirical(sys, pocket, coords)
        require(
            np.allclose(raw[: len(rr)], s.x[rr, 13:706], atol=1.0e-4, rtol=1.0e-5),
            "Recomputed score terms changed",
        )
        energies = raw @ weights[chronicle.key(assignment[h])]
        radial, local, overlap = measure.measure(sys, coords)
        peaks, _ = sextant._sextant.match(sites, sys.ligand, coords)
        x[o] = np.column_stack((main, energies, peaks, raw, local, radial))
        geom[h][np.ix_(idx, idx)] = overlap
    return len(blocks)


def layout(t, base):
    s = sundial.read(t, base / "early")
    old = samples.read(t, base / "cache")
    assign, records, cert = chronicle.read(t, base, old, s)
    grid = align(s, old)
    h = load(base / "azimuth/manifest.json")
    require(
        digest(h) == s.header["input"]
        and s.header["criterion"] == "RMSD and clearance",
        "Candidate source mismatch",
    )
    lineage = dict(
        source=source(), new=digest(s.header), old=digest(old.certificate), scores=cert
    )
    return s, old, grid, h["rows"], assign, records, lineage


def run(kit, base, out, workers):
    global _data
    with Training(kit) as t:
        s, old, grid, rows, assignment, records, stamp = layout(t, base)
    matrices = {k: component(v) for k, v in records.items()}
    out.mkdir(exist_ok=False)
    path = out / "poses.npy"
    pairs = out / "pairs.npy"
    x = np.lib.format.open_memmap(
        path, mode="w+", dtype="f", shape=(int((grid >= 0).sum()), TOTAL)
    )
    geom = np.lib.format.open_memmap(
        pairs, mode="w+", dtype="f", shape=(*grid.shape, 27, 5)
    )
    write(out / "setup.json", stamp)
    _data = (s, old, grid, base / "azimuth", rows, assignment, matrices, x, geom)
    start = monotonic()
    done = 0
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, n in enumerate(pool.map(describe, range(len(rows)), chunksize=3), 1):
            done += n
            if i in (1, 10, len(rows)) or i % 250 == 0:
                print(i, done, round(monotonic() - start, 2), flush=True)
    require(done == len(grid) and np.isfinite(geom).all(), "Incomplete comparisons")
    for k in range(0, len(x), 10000):
        require(np.isfinite(x[k : k + 10000]).all(), "Bad pose features")
    x.flush()
    geom.flush()
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            poses=sha(path),
            pairs=sha(pairs),
            size=len(x),
            seconds=monotonic() - start,
            workers=workers,
        ),
    )


def study(t, base, *, joint=False, features=True, check_files=True):
    s, old, grid, _, _, _, stamp = layout(t, base)
    d = transfer(s, old, grid, s.d, old.distance)
    home = base / "polaris"
    meta = load(home / "manifest.json")
    require(
        meta["source"] == stamp and meta["size"] == len(d), "Comparison table changed"
    )
    if joint:
        u, v, criterion = gloaming.labels(base, base / "gloaming", s, old)
    else:
        u = s.y
        v = np.where(
            np.isnan(old.distance),
            -1,
            (old.distance <= 2.0) & (old.common[:, 10] >= 0.75),
        ).astype(np.int8)
        criterion = "clearance"
    y = transfer(s, old, grid, u, v)
    hidden = np.repeat(s.held, (grid >= 0).sum(1))
    require(
        np.array_equal(np.isnan(d), hidden)
        and np.array_equal(y == -1, hidden)
        and np.isin(y[~hidden], [0, 1]).all(),
        "Labels crossed folds",
    )
    x = pairs = None
    if features:

        def array(k):
            p = home / (k + ".npy")
            if check_files:
                require(sha(p) == meta[k], "Corrupt comparison data")
            return np.load(p, allow_pickle=False, mmap_mode="r")

        x = array("poses")
        pairs = array("pairs")
        require(
            x.shape == (len(d), TOTAL) and pairs.shape == (*grid.shape, 27, 5),
            "Bad feature layout",
        )
    header = dict(
        stage=digest(meta),
        targets=criterion,
        intake=digest(stamp),
        protocol=t.provenance(),
    )
    new = replace(s, grid=grid, d=d, y=y, x=x, raw=None, header=header)
    return new, pairs, s, old


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, required=True)
    run(**vars(p.parse_args()))
