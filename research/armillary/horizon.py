"""Horizon. Measure extra terms over the entire unfitted search.

These capsules carry only features in the order of the corresponding raw
candidate archive. Neither a fold's weights nor labels are needed here.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.tributary import chemistry
from research.tributary.kit import Training, load, digest, write, sha
from research.tributary.sample import packet
from . import capsule, orrery, sundog
from .samples import require


class Rings:
    name = "halo"
    width = sundog.WIDTH

    @staticmethod
    def provenance():
        return dict(
            code=sha(sundog.__file__),
            kernel=sha(Path(sundog.__file__).with_suffix(".cpp")),
            schema={k: v.tolist() for k, v in sundog.columns().items()},
        )

    @staticmethod
    def measure(system, poses):
        return sundog.measure(system, poses)[0]

    @staticmethod
    def columns():
        return sundog.columns()


def init(kit):
    global _inputs
    _inputs = packet(kit)


def measure(i):
    start = monotonic()
    folder, rows, family, dest = _job
    system = chemistry.prepare(*_inputs.inputs(_inputs.ids[i]))
    raw = capsule.get(folder, rows[i])
    require(np.array_equal(raw["symmetry"], system.symmetry), "Changed query")
    poses = raw["xyz"]
    x = family.measure(system, poses).astype(np.float32, copy=False)
    require(
        x.shape == (len(poses), family.width) and np.isfinite(x).all(),
        "Bad measurements",
    )
    record = capsule.put(dest, i, features=x)
    return dict(**record, raw=rows[i]["sha256"]), monotonic() - start


def setup(t, base, family):
    ctrl = load(base / "ephemeris/control.json")
    rows, proof = orrery.checked(t, base / "orrery", ctrl)
    return rows, dict(
        data=t.provenance(),
        raw=proof,
        code=sha(__file__),
        family=family.name,
        features=family.provenance(),
        width=family.width,
    )


def run(kit, base, workers, family=Rings):
    global _job
    with Training(kit) as t:
        rows, stamp = setup(t, base, family)
    out = base / family.name
    out.mkdir(exist_ok=False)
    start = monotonic()
    _job = base / "orrery", rows, family, out
    work = 0.0
    records = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, (row, seconds) in enumerate(
            pool.map(measure, range(len(rows)), chunksize=3), 1
        ):
            records.append(row)
            work += seconds
            if i == 1 or i % 250 == 0 or i == len(rows):
                print(i, round(work, 2), round(monotonic() - start, 2), flush=True)
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            rows=records,
            sealed=digest(records),
            seconds=monotonic() - start,
            summed=work,
            workers=workers,
            poses=sum(r["poses"] for r in rows),
        ),
    )


def verify(t, base, family):
    raw, stamp = setup(t, base, family)
    book = load(base / family.name / "manifest.json")
    rows = book["rows"]
    require(
        stamp == book["source"]
        and len(raw) == len(rows)
        and book["sealed"] == digest(rows)
        and book["poses"] == sum(r["poses"] for r in raw)
        and [r["index"] for r in rows] == list(range(len(raw)))
        and [r["raw"] for r in rows] == [r["sha256"] for r in raw],
        "Mismatched contact archive",
    )
    return rows, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
