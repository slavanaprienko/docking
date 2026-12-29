"""Oriel. Measure local protein fields before fitting an atom-identity model.

Two disjoint tables and processes. One table contains positions for training
the field. Only the application table supplies candidate coordinates.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.tributary import chemistry
from research.tributary.kit import Training, load, write, sha, digest
from research.tributary.sample import packet
from . import capsule, orrery, sundial, _oriel
from .samples import require

GROUP = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 11, 11, 6, 4, 10], np.int8)
CLASSES = 12
WIDTH = 160
SPATIAL = np.r_[(np.arange(150).reshape(-1, 10)[:, :6]).ravel(), 150:156]
OBS = 6
FILES = ("points", "types")


@dataclass
class Layout:
    s: sundial.Study
    atoms: np.ndarray
    query: np.ndarray
    atoms_at: np.ndarray
    rows: list
    raw: list
    source: dict


def layout(t, base):
    s = sundial.read(t, base / "early")
    h = load(base / "azimuth/manifest.json")
    ctrl = load(base / "ephemeris/control.json")
    raw, source = orrery.checked(t, base / "orrery", ctrl)
    n = np.array([r["atoms"] for r in raw], int)
    q = np.r_[0, n.cumsum()]
    offsets = np.r_[0, np.cumsum(n[s.case] * (s.grid[:, :9] >= 0).sum(1))]
    require(
        digest(h) == s.header["input"]
        and len(raw) == len(h["rows"]) == len(t.ids)
        and min(n) >= 3
        and max(n) <= 160,
        "Changed raw placement grid",
    )
    key = dict(
        data=t.provenance(),
        study=digest(s.header),
        grid=digest(h),
        raw=source,
        code=sha(__file__),
        engine=sha(Path(__file__).with_suffix(".cpp")),
        chemistry=sha(chemistry.__file__),
    )
    return Layout(s, n, q, offsets, h["rows"], raw, key)


def init(kit):
    global _t
    _t = packet(kit)


def learning(base, m, i, mol):
    graph = _t.inputs(_t.ids[i])[1]
    indices, target = _t.targets.map_coordinates(
        graph, _t.data.read(_t.ids[i], "truth.sdf")
    )
    require(
        indices == _t.targets.molecule(graph)[1] and len(target) == len(mol.ligand),
        "Misaligned fit atom",
    )
    target = np.array(target)
    # A paired displacement cancels the leading bias of the local jitter.
    delta = np.random.default_rng(17403 + i).normal(0, 0.35, target.shape)
    proposals = capsule.get(base / "orrery", m.raw[i])
    # The entries precede any of the empirical scoring or selection steps.
    idx = np.r_[0, proposals["counts"].cumsum()[:-1]][[0, 1, 4]]
    sites = np.concatenate(
        [np.stack((target, target + delta, target - delta)), proposals["xyz"][idx]]
    )
    require(sites.shape == (OBS, m.atoms[i], 3), "Wrong training size")
    return sites.transpose(1, 0, 2).reshape(-1, 3), OBS * m.query[i : i + 2]


def testing(base, m, i):
    s = m.s
    rows = np.flatnonzero(s.case == i)
    book = capsule.get(base / "azimuth", m.rows[i])
    groups = []
    for k in rows:
        mask = (book["fold"] == s.fold[k]) & (book["origin"] == 0)
        raw = s.grid[k, :9]
        require(
            np.array_equal(s.raw[raw[raw >= 0]], book["raw"][mask]),
            "Unexpected ordering",
        )
        groups.append(book["xyz"][mask])
    require(
        np.array_equal(rows, np.arange(rows[0], rows[-1] + 1)), "Discontinuous rows"
    )
    poses = np.concatenate(groups)
    require(poses.shape[1:] == (m.atoms[i], 3), "Wrong query size")
    return poses.reshape(-1, 3), m.atoms_at[[rows[0], rows[-1] + 1]]


def prepare(i):
    base, m, fit, fields, kinds = _job
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    points, (a, b) = learning(base, m, i, system) if fit else testing(base, m, i)
    values = _oriel.measure(system.protein, points)
    require(
        len(system.ligand) == m.atoms[i]
        and values.shape == (b - a, WIDTH)
        and np.isfinite(values).all(),
        "Dropped atom",
    )
    fields[a:b] = values
    kinds[m.query[i] : m.query[i + 1]] = GROUP[system.ligand[:, 3].astype(int)]
    return b - a


def shapes(m, fit):
    count = m.query[-1] * OBS if fit else m.atoms_at[-1]
    return [("f", (count, WIDTH)), ("b", (m.query[-1],))]


def run(kit, base, out, fit, workers):
    global _job
    start = monotonic()
    with Training(kit) as t:
        m = layout(t, base)
    out.mkdir(exist_ok=False)
    buf = [
        np.lib.format.open_memmap(out / (n + ".npy"), mode="w+", dtype=d, shape=s)
        for n, (d, s) in zip(FILES, shapes(m, fit), strict=True)
    ]
    _job = base, m, fit, *buf
    count = 0
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, value in enumerate(
            pool.map(prepare, range(len(m.rows)), chunksize=4), 1
        ):
            count += int(value)
            if i == 1 or i % 500 == 0 or i == len(m.rows):
                print(i, count, round(monotonic() - start, 1), flush=True)
    require(count == len(buf[0]), "Incomplete chemistry")
    for arr in buf:
        arr.flush()
    write(
        out / "manifest.json",
        dict(
            source=m.source,
            learning=fit,
            points=count,
            workers=workers,
            files={k: sha(out / (k + ".npy")) for k in FILES},
            seconds=monotonic() - start,
        ),
    )


def read(m, folder, *, fit):
    stamp = load(folder / "manifest.json")
    require(
        stamp["source"] == m.source and stamp["learning"] == fit, "Wrong field role"
    )
    values = []
    for key, (dtype, shape) in zip(FILES, shapes(m, fit), strict=True):
        file = folder / (key + ".npy")
        data = np.load(file, mmap_mode="r", allow_pickle=False)
        require(
            stamp["files"][key] == sha(file)
            and data.dtype == np.dtype(dtype)
            and data.shape == shape,
            "Incomplete atom table",
        )
        values.append(data)
    require(values[1].min() >= 0 and values[1].max() < CLASSES, "Unknown chemistry")
    return *values, digest(stamp)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--fit", action="store_true")
    run(**vars(p.parse_args()))
