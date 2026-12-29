"""Gloaming. Apply the pinned physical checks only to the inner fitting lists.

The scoring process reads no outer predictions as labels. This produces
one dense vector per source aligned to the corresponding training cache.
The outer entries remain masked. A single query may have many duplicate
proposals, so the evaluator caches only SDFs with identical bytes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import numpy as np

from docking.tributary.output import as_sdf
from research.tributary.kit import digest, sha, load, write, Training
from . import umbra, capsule, apogee


def generations(base):
    home = base / "cache"
    stamp = load(home / "samples.json")

    def array(k):
        f = home / (k + ".npy")
        if sha(f) != stamp["arrays"][k]:
            raise ValueError("Changed conventional search")
        return np.load(f, mmap_mode="r", allow_pickle=False)

    old = tuple(
        array(k) for k in ("case", "outer", "row", "distance", "offset", "positions")
    )
    book = load(base / "azimuth/manifest.json")
    data, stamp2 = apogee.data(base)
    cert = dict(
        shallow=digest(stamp),
        full=digest(book),
        distances=stamp2,
        protocol=umbra.PROTOCOL,
        evaluator=umbra.EVALUATOR,
        config=umbra.CONFIG,
        code=sha(__file__),
        writer=sha(base / "ephemeris/scoring.json"),
    )
    return old, book["rows"], data, cert


@lru_cache(maxsize=1)
def state(kit, base):
    return umbra.state(kit, base / "ephemeris/control.json")


def one(job):
    from docking_benchmarks.poses import score_pose

    kit, base, i = job
    t, ctrl, judge = state(kit, base)
    case, outer, grid, d, offset, points = _old
    z = _rows[i]
    take = grid[(case == i) & (~outer)]
    ids = take[take >= 0]
    key = t.ids[i]
    query, _ = t.targets.molecule(t.inputs(key)[1])
    u = capsule.get(base / "azimuth", z)
    if z["held"] != ctrl["member"][i] or i != z["index"]:
        raise ValueError("Misaligned source")
    held = u["fold"] == z["held"]
    coordinates = u["xyz"][~held]
    if np.any(offset[ids + 1] - offset[ids] != coordinates.shape[1]):
        raise ValueError("Different molecule")
    old_poses = points[offset[ids][:, None] + np.arange(coordinates.shape[1])]
    seen = {}
    with TemporaryDirectory() as tmp:
        root = None

        def check(xyz, r):
            nonlocal root
            if not np.isfinite(r) or r < 0:
                raise ValueError("Missing fitting distance")
            if r > 2.001:
                return -2
            sdf = as_sdf(query, xyz, engine="keystone").encode()
            if sdf not in seen:
                if root is None:
                    root = t.data.extract(key, Path(tmp) / "molecule", labels=True)
                pred = root / "candidate.sdf"
                pred.write_bytes(sdf)
                result = score_pose(judge, root, pred, root / "truth.sdf")
                fail = sum(
                    1 << j for j, v in enumerate(result["flags"].values()) if not v
                )
                if len(result["flags"]) != 20 or result["joint"] != (
                    fail == 0 and result["geometry"]
                ):
                    raise ValueError("Short physical test")
                seen[sdf] = (result["rmsd"], fail)
            actual, flags = seen[sdf]
            if (
                actual is None
                or abs(r - actual) > 0.001
                or (r <= 2.0) != (actual <= 2.0)
            ):
                raise ValueError(f"Unmatched distance in row {i}")
            return flags

        return dict(
            index=i,
            shallow=[check(x, r) for x, r in zip(old_poses, d[ids], strict=True)],
            full=[
                check(x, r) for x, r in zip(coordinates, _data[i]["poses"], strict=True)
            ],
            checks=len(seen),
        )


def run(kit, base, out, workers, seeds):
    from docking_benchmarks import poses, protocol

    if (
        sha(poses.__file__) != umbra.EVALUATOR
        or sha(protocol.__file__) != umbra.PROTOCOL
    ):
        raise ValueError("Wrong scoring environment")
    poses.make_evaluator()
    global _old, _rows, _data
    _old, _rows, _data, stamp = generations(base)
    with Training(kit) as data:
        if data.provenance() != load(base / "cache/samples.json")["training"] or len(
            data.ids
        ) != len(_rows):
            raise ValueError("Inconsistent case count")
    start = monotonic()
    out.mkdir(exist_ok=False)
    write(out / "setup.json", stamp)
    seen = set()
    count = 0
    dest = out / "checks.jsonl"
    with dest.open("x") as h:

        def add(row):
            nonlocal count
            i = row["index"]
            if i in seen or not 0 <= i < len(_rows):
                raise ValueError("More than one result per case")
            seen.add(i)
            count += row["checks"]
            h.write(json.dumps(row, allow_nan=False) + "\n")
            h.flush()
            if len(seen) % 100 == 0 or len(seen) in (1, 10, len(_rows)):
                print(
                    len(seen),
                    len(_rows),
                    count,
                    round(monotonic() - start, 1),
                    flush=True,
                )

        for path in seeds:
            if load(path / "setup.json") != stamp:
                raise ValueError("Resumed a different run")
            with (path / "checks.jsonl").open() as f:
                for v in map(json.loads, f):
                    add(v)
        jobs = sorted(
            (i for i in range(len(_rows)) if i not in seen),
            key=lambda j: -_rows[j]["seconds"],
        )
        import multiprocessing as mp

        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for fut in as_completed([pool.submit(one, (kit, base, j)) for j in jobs]):
                add(fut.result())
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            results=sha(dest),
            seconds=monotonic() - start,
            total=count,
            workers=workers,
            cases=len(seen),
        ),
    )


def labels(base, folder, s, old):
    m = load(folder / "manifest.json")
    source = generations(base)[-1]
    file = folder / "checks.jsonl"
    if m["source"] != source or m["results"] != sha(file) or m["cases"] != len(s.check):
        raise ValueError("Unexpected fitting labels")
    if not (
        np.array_equal(s.case, old.case)
        and np.array_equal(s.held, old.outer)
        and np.array_equal(s.fold, old.fold)
    ):
        raise ValueError("Different fold order")
    with file.open() as f:
        rows = sorted(map(json.loads, f), key=lambda v: v["index"])
    if [v["index"] for v in rows] != list(range(len(s.check))):
        raise ValueError("Incomplete fitting results")

    def convert(tag, d):
        active = np.isfinite(d)
        flags = np.concatenate([np.asarray(v[tag], int) for v in rows])
        if (
            len(flags) != active.sum()
            or not ((flags >= 0) | (flags == -2)).all()
            or np.any(flags >= 1 << 20)
            or not np.array_equal(flags == -2, d[active] > 2.001)
        ):
            raise ValueError("Unverified outcome")
        y = np.full(len(d), -1, np.int8)
        y[active] = (flags == 0) & (d[active] <= 2.0)
        return y

    return convert("full", s.d), convert("shallow", old.distance), digest(m)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--seeds", nargs="*", type=Path, default=[])
    run(**vars(p.parse_args()))
