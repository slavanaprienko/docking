"""Sextant. Does an orientation satisfy sites identified in the empty pocket?"""

import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import numpy as np

from docking.tributary import chemistry
from research.tributary.kit import Training, digest, sha, load, write
from research.tributary.sample import packet
from . import _sextant, capsule, sundial
from .samples import require

ROLES = (
    "volume",
    "apolar",
    "aromatic",
    "donor",
    "acceptor",
    "cation",
    "anion",
    "metal",
)
FIELDS = (
    "occupied",
    "matched",
    "close",
    "buried",
    "wrong",
    "backbone",
    "capacity",
    "charge",
    "best",
    "worst",
)
VOTES = ("retained", "exclusive", "first", "strong")
SITES = len(FIELDS) * len(ROLES)
WIDTH = SITES + len(VOTES) * len(ROLES)


def source():
    return dict(
        kernel=sha(Path(__file__).with_suffix(".cpp")),
        algorithm=sha(__file__),
        types=sha(Path(chemistry.__file__)),
        atoms=sha(Path(chemistry.__file__).with_name("native") / "chemistry.hpp"),
    )


def agreement(sites, contacts, expert):
    """One maximum per other potential. Each term sees this block alone."""
    data = np.zeros((len(expert), len(ROLES), len(VOTES)), dtype="f")
    require(
        contacts.shape == (len(expert), len(sites)) and set(expert) == {0, 1, 2},
        "Missing expert",
    )
    for k in range(3):
        mine = expert == k
        other = [contacts[expert == j] for j in range(3) if j != k]
        top = np.stack([v[0] for v in other]).mean(0)
        best = np.stack([v.max(0) for v in other])
        shared = best.mean(0)
        score = (
            np.stack((shared, 1 - shared, top, best.min(0)), axis=-1) * sites[:, 4:5]
        )
        q = contacts[mine]
        # Sum by probe type after capping each site's contribution.
        onehot = sites[:, 3, None] == np.arange(len(ROLES))
        data[mine] = np.einsum("nl,lk,lr->nrk", q, score, onehot, optimize=True)
    return data.reshape(len(expert), -1)


def setup(kit, root):
    global _t, _root
    _t = packet(kit)
    _root = root


def one(row):
    j = row["index"]
    s = chemistry.prepare(*_t.inputs(_t.ids[j]))
    archived = capsule.get(_root, row)
    begin = monotonic()
    sites = _sextant.scan(s.protein, s.box)
    build = monotonic() - begin
    x, c = _sextant.match(sites, s.ligand, archived["xyz"])
    stop = monotonic()
    part = []
    for fold in sorted(set(archived["fold"])):
        keep = archived["fold"] == fold
        part.append(agreement(sites, c[keep], archived["origin"][keep]))
    times = (len(sites), build, stop - begin - build)
    return (
        j,
        archived["fold"],
        archived["origin"],
        np.column_stack((x, np.vstack(part))),
        times,
    )


def run(kit, base, cache, out, workers):
    with Training(kit) as t:
        s = sundial.read(t, cache)
        root = base / "azimuth"
        table = load(root / "manifest.json")
        require(digest(table) == s.header["input"], "Different proposal lists")
    out.mkdir(exist_ok=False)
    start = monotonic()
    path = out / "probes.npy"
    x = np.lib.format.open_memmap(path, mode="w+", dtype="f", shape=(len(s.x), WIDTH))
    j = 0
    times = []
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(kit, root)) as pool:
        for i, result in enumerate(pool.map(one, table["rows"], chunksize=5)):
            h, fold, origin, a, clock = result
            require(i == h, "Wrong proposal set")
            active = np.flatnonzero(s.case == i)
            grid = s.grid[active]
            seen = grid >= 0
            checked = grid[seen]
            require(
                np.array_equal(checked, np.arange(j, j + len(a)))
                and np.array_equal(np.repeat(s.fold[active], seen.sum(1)), fold)
                and np.array_equal(
                    np.searchsorted([9, 13], np.where(seen)[1], side="right"), origin
                ),
                "Block mismatch",
            )
            times.append(clock)
            x[j : j + len(a)] = a
            j += len(a)
            if i % 500 == 0:
                print(i, j, round(monotonic() - start, 2), flush=True)
    require(j == len(x) and np.isfinite(x).all(), "Invalid site response")
    x.flush()
    stamp = dict(
        study=digest(s.header),
        source=source(),
        inputs=sha(path),
        totals=np.sum(times, axis=0).tolist(),
        seconds=monotonic() - start,
    )
    write(out / "index.json", stamp)
    print(stamp["totals"], stamp["seconds"])


def read(s, base):
    stamp = load(base / "index.json")
    path = base / "probes.npy"
    require(
        stamp["study"] == digest(s.header)
        and stamp["source"] == source()
        and stamp["inputs"] == sha(path),
        "Site inputs changed",
    )
    out = np.load(path, allow_pickle=False, mmap_mode="r")
    require(
        out.shape == (len(s.x), WIDTH) and np.isfinite(out).all(), "Bad measurements"
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "cache", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, required=True)
    run(**vars(p.parse_args()))
