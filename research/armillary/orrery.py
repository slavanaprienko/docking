"""Regenerate six independent starts once, before attaching any training label.

The six streams share a sampler and a site. They are correlated, so we
distinguish agreement between starting shapes from replication of one start.
Verify the original end-to-end choice in the same run without discarding
any of the other poses.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import monotonic

import numpy as np

from docking.keystone import truss, studio, origami, trellis
from docking.tributary import chemistry
from research.tributary.kit import Training, sha, load, write, digest
from research.tributary.sample import machine, packet
from . import capsule, ephemeris
from .samples import require


def source():
    engine = Path(truss.__file__).parents[1]
    code = {
        p.relative_to(engine).as_posix(): sha(p)
        for folder in ("tributary", "keystone", "rapids")
        for p in (engine / folder).rglob("*")
        if p.suffix in {".cpp", ".py", ".hpp"}
    }
    return dict(
        generator=sha(__file__),
        codec=sha(capsule.__file__),
        controls=sha(ephemeris.__file__),
        engine=digest(code),
        config=digest(list(truss.CONFIG.items())),
    )


def materialize(inputs, terms, model):
    system = chemistry.prepare(*inputs)
    shapes, _ = origami.choose(system)
    xyz, x, names, pools = studio.candidates(system, shapes, truss.CONFIG)
    extra, y = trellis.measure(system, xyz)
    features = np.column_stack((x, y))
    counts = np.asarray([len(m["xyz"]) for m in pools.values()], np.int32)
    require(
        truss.schema(names + extra) == terms
        and tuple(pools) == tuple(truss.CONFIG)
        and features.dtype == np.float32
        and xyz.dtype == np.float64
        and len(counts) == 6
        and sum(counts) == len(xyz)
        and min(counts) > 0,
        "Incorrect pose table",
    )
    point, j = truss.choose(
        system, xyz, features, model["score"], model["force"], model["selector"]
    )
    saved = BytesIO()
    np.savez(saved, **pools["reach"])
    return (
        dict(
            xyz=xyz,
            x=features.T.copy(),
            counts=counts,
            symmetry=np.asarray(system.symmetry, np.int32),
        ),
        dict(
            pick=j,
            first=ephemeris.fingerprint(system.mol, point),
            reach=sha256(saved.getvalue()).hexdigest(),
            atoms=xyz.shape[1],
            hinges=len(system.hinges),
            poses=len(xyz),
        ),
    )


def initialize(kit, controls, out):
    global _kit, _ctrl, _out
    _kit = kit
    _ctrl = controls
    _out = out


def one(index):
    start = monotonic()
    t = packet(_kit)
    k = _ctrl["member"][index]
    inputs = t.inputs(t.ids[index])
    items, stats = materialize(inputs, _ctrl["terms"], _ctrl["parameters"][str(k)])
    elapsed = monotonic() - start
    saved = capsule.put(_out, index, **items)
    return dict(
        **saved,
        **stats,
        match=stats["first"] == _ctrl["expected"][index],
        reach_match=stats["reach"] == _ctrl["reach"][index],
        fold=k,
        seconds=round(elapsed, 5),
        elapsed=round(monotonic() - start, 5),
    )


def generate(kit, control, out, workers, pilot=0):
    ctrl = load(control)
    with Training(kit) as t:
        ephemeris.verify(t, ctrl)
        n = pilot or len(t.ids)
        require(1 <= n <= len(t.ids) and workers > 0, "Bad number of jobs")
        # Longer molecules first to reduce the last wave of idle workers.
        order = sorted(range(n), key=lambda i: -len(t.inputs(t.ids[i])[1]))
    out.mkdir(exist_ok=False)
    begin = monotonic()
    rows = []
    start = dict(
        source=source(),
        env=machine(),
        controls=digest(ctrl),
        pilot=pilot,
        workers=workers,
        n=n,
    )
    write(out / "setup.json", start)
    with (
        (out / "progress.jsonl").open("x") as log,
        ProcessPoolExecutor(
            workers, initializer=initialize, initargs=(kit, ctrl, out)
        ) as pool,
    ):
        jobs = [pool.submit(one, i) for i in order]
        for job in as_completed(jobs):
            record = job.result()
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            rows.append(record)
            if len(rows) in (1, 8, 32, n) or len(rows) % 100 == 0:
                print(
                    len(rows),
                    n,
                    "matches",
                    sum(r["match"] for r in rows),
                    "reach",
                    sum(r["reach_match"] for r in rows),
                    "s",
                    round(monotonic() - begin, 1),
                    "MB",
                    sum(r["length"] for r in rows) // 10**6,
                    flush=True,
                )
    rows.sort(key=lambda r: r["index"])
    write(
        out / "manifest.json",
        dict(**start, results=digest(rows), rows=rows, wall=monotonic() - begin),
    )
    require(
        all(r["match"] and r["reach_match"] for r in rows) or pilot,
        "Mismatch with the published training control",
    )


def checked(t, folder, control, allow_pilot=False):
    m = load(folder / "manifest.json")
    ephemeris.verify(t, control)
    rows = m["rows"]
    require(
        m["controls"] == digest(control)
        and m["source"] == source()
        and m["results"] == digest(rows)
        and len(rows) == m["n"]
        and ([r["index"] for r in rows] == list(range(len(rows)))),
        "Inconsistent raw pool",
    )
    require(
        (m["pilot"] and allow_pilot) or (not m["pilot"] and len(rows) == len(t.ids)),
        "Incomplete cache",
    )
    for j, r in enumerate(rows):
        require(
            r["fold"] == control["member"][j]
            and r["match"]
            and r["reach_match"]
            and r["reach"] == control["reach"][j]
            and r["first"] == control["expected"][j],
            "Prediction replay failed",
        )
    return rows, digest(m)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "control", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--pilot", type=int, default=0)
    generate(**vars(p.parse_args()))
