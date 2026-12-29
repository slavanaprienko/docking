"""Build local contact and symmetry-aware ensemble features from immutable inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing
from time import monotonic
import platform
import numpy as np

from docking.tributary import chemistry
from docking.rapids import cairn
from docking.keystone import sites, skin, trellis
from research.tributary.kit import Training, digest, sha, write, load
from .samples import require, read
from . import _meridian


def source():
    here = Path(__file__).parent
    return dict(
        code=sha(__file__),
        kernel=sha(here / "meridian.cpp"),
        types=sha(chemistry.__file__),
        header=sha(Path(chemistry.__file__).parent / "native/chemistry.hpp"),
        contacts=sha(cairn.__file__),
        prior=[sha(Path(m.__file__).with_suffix(".cpp")) for m in (skin, trellis)],
        polar=sha(Path(sites.__file__).with_name("key.cpp")),
    )


def empirical(system, pocket, positions):
    """Measure both previously fitted scores on the same corrected coordinates.

    Comparison uses only terms computable from a rigid pose. The original
    search trajectory, gradient history, and original torsions are excluded.
    """
    primary, _ = pocket.measurements(
        positions,
        np.zeros((len(positions), 2)),
        np.zeros((len(positions), len(system.hinges))),
    )
    part = cairn.reduce_pairs(primary.astype("f"))
    full = np.column_stack(
        [
            part,
            sites.measure(system, positions)[1],
            skin.measure(system, positions)[1],
            trellis.measure(system, positions)[1],
        ]
    )
    require(
        full.shape == (len(positions), 693) and np.isfinite(full).all(),
        "Wrong empirical terms",
    )
    return full.astype("f", copy=False)


def measure(system, poses):
    # A graph match may swap a donor N and an acceptor N. Their contact
    # assignments are chemically distinct even if the elements agree.
    types = system.ligand[:, 3]
    maps = np.asarray(system.symmetry, np.int32)
    keep = maps[np.all(types[maps] == types, axis=1)]
    if not len(keep):
        keep = np.arange(len(types), dtype=np.int32)[None, :]
    return _meridian.describe(system.protein, system.ligand, poses, keep)


def initialize(kit):
    # Forked processes cannot seek on the same zip file description.
    global _train
    _train = Training(kit)


def one(i):
    s = chemistry.prepare(*_train.inputs(_train.ids[i]))
    start, end = _blocks[i : i + 2]
    begin, finish = _poses[start], _poses[end]
    atom = _store.offset
    coords = _store.positions[atom[begin] : atom[finish]].reshape(
        finish - begin, len(s.ligand), 3
    )
    _out["empirical"][begin:finish] = empirical(s, s.native(), coords)
    for k in range(start, end):
        a, b = _poses[k : k + 2]
        radial, local, pairs = measure(s, coords[a - begin : b - begin])
        require(
            np.isfinite(pairs).all()
            and np.isfinite(radial).all()
            and np.isfinite(local).all(),
            "Non-finite measurements",
        )
        _out["radial"][a:b] = radial
        _out["local"][a:b] = local
        active = np.flatnonzero(_store.row[k] >= 0)
        _out["overlap"][k][np.ix_(active, active)] = pairs
    return len(coords)


def build(kit, cache, dest, workers, pilot=0):
    global _train, _store, _blocks, _poses, _out
    with Training(kit) as _train:
        _store = read(_train, cache)
        _blocks = np.r_[0, np.cumsum(np.bincount(_store.case))]
        _poses = np.r_[0, np.cumsum(_store.width)]
        n = pilot or len(_train.ids)
        blocks = _blocks[n]
        m = _poses[blocks]
        shapes = {
            "empirical": (m, 693),
            "radial": (m, 1404),
            "local": (m, 208),
            "overlap": (blocks, 19, 19, 5),
        }
        dest.mkdir(exist_ok=False)
        _out = {
            k: np.lib.format.open_memmap(
                dest / (k + ".npy"), mode="w+", dtype="f", shape=tuple(map(int, v))
            )
            for k, v in shapes.items()
        }
        start = monotonic()
        total = 0
        with ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("fork"),
            initializer=initialize,
            initargs=(kit,),
        ) as ex:
            for i, count in enumerate(ex.map(one, range(n), chunksize=6), 1):
                total += count
                if i % 400 == 0 or i == n:
                    print(i, total, round(monotonic() - start, 2), flush=True)
        require(total == m, "Lost a training case")
        for x in _out.values():
            x.flush()
        write(
            dest / "measure.json",
            dict(
                samples=digest(_store.certificate),
                rows=n,
                poses=int(m),
                workers=workers,
                hardware=platform.machine(),
                seconds=monotonic() - start,
                source=source(),
                binary=sha(_meridian.__file__),
                arrays={k: sha(dest / (k + ".npy")) for k in shapes},
            ),
        )


def measured(s, path):
    h = load(path / "measure.json")
    require(
        h["rows"] == len(s.check)
        and h["source"] == source()
        and h["samples"] == digest(s.certificate)
        and h["poses"] == len(s.distance),
        "Wrong chemical measurements",
    )
    out = {}
    for k in ("empirical", "local", "radial", "overlap"):
        p = path / (k + ".npy")
        require(sha(p) == h["arrays"][k], "Changed measurements")
        out[k] = np.load(p, mmap_mode="r", allow_pickle=False)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "cache", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--pilot", type=int, default=0)
    build(**vars(parser.parse_args()))
