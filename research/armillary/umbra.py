"""Score fixed training poses. Keep all outer outcomes in a separate file.

Evaluate each potentially successful SDF against the same 20 physical checks
as Truss. Missing values are errors. The extra 0.001 angstrom catches roundoff
at the threshold. Poses farther away already fail the geometric requirement.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
from rdkit import Chem
from docking.tributary.output import as_sdf
from research.tributary.kit import Training, digest, sha, load, write
from research.rapids.channel import measured
from . import capsule, reseal


@lru_cache(maxsize=1)
def state(kit, control):
    from docking_benchmarks.poses import make_evaluator

    ctrl = load(control)
    t = Training(kit)
    if t.provenance() != ctrl["data"]:
        raise ValueError("Unexpected training data")
    writer = load(control.with_name("scoring.json"))
    if (
        writer["control"] != digest(ctrl)
        or writer["source"] != sha(reseal.__file__)
        or writer["poses"] != sha(control.with_name("archived.npz"))
    ):
        raise ValueError("Unknown scorer-side serialization")
    return t, dict(ctrl, expected=writer["expected"]), make_evaluator()


def score(job):
    from docking_benchmarks.poses import score_pose

    kit, control, folder, row = job
    t, ctrl, judge = state(kit, control)
    record = capsule.get(folder, row)
    j = row["index"]
    key = t.ids[j]
    raw = t.data.read(key, "truth.sdf")
    truth = Chem.MolFromMolBlock(raw.decode(), sanitize=False, removeHs=False)
    query, _ = t.targets.molecule(t.inputs(key)[1])
    held = record["fold"] == ctrl["member"][j]
    if row["held"] != ctrl["member"][j] or not held.any():
        raise ValueError("Changed fold")
    xyz = record["xyz"]
    active = np.flatnonzero(held & (record["origin"] == 0))
    picked = active[row["choice"]]
    if row["choice"] < 0 or row["choice"] >= 5 or len(xyz) != row["poses"]:
        raise ValueError("Bad control choice")
    d = np.asarray(measured(truth, query, xyz))
    if not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Bad geometry")
    # Score identical output bytes once, including a duplicated orientation
    # proposed by several experts inside a fold.
    cache = {}
    results = []
    with TemporaryDirectory() as tmp:
        root = t.data.extract(key, Path(tmp) / "case", labels=True)
        out = root / "prediction.sdf"
        for local, r in enumerate(d):
            if r > 2.001 and local != picked:
                results.append([float(r), None])
                continue
            sdf = as_sdf(query, xyz[local], engine="keystone").encode()
            code = sha256(sdf).hexdigest()
            if local == picked and code != ctrl["expected"][j]:
                raise ValueError("Control SDF changed")
            if code not in cache:
                out.write_bytes(sdf)
                v = score_pose(judge, root, out, root / "truth.sdf")
                if (
                    len(v["flags"]) != 20
                    or v["rmsd"] is None
                    or (v["joint"] != (v["geometry"] and all(v["flags"].values())))
                ):
                    raise ValueError("Incomplete physical result")
                cache[code] = (
                    v["rmsd"],
                    sum(
                        (1 << k)
                        for k, flag in enumerate(v["flags"].values())
                        if not flag
                    ),
                )
            dist, fail = cache[code]
            if abs(dist - r) > 0.001 or (dist <= 2) != (r <= 2):
                raise ValueError(f"Unmatched geometry in row {j}")
            results.append([float(dist), fail])
    return dict(
        index=j,
        source=row["sha256"],
        checked=len(cache),
        train=[v for v, h in zip(results, held, strict=True) if not h],
        check=[v for v, h in zip(results, held, strict=True) if h],
    )


def run(kit, control, folder, out, workers, stream=False):
    from docking_benchmarks import poses, protocol
    import sys

    poses.make_evaluator()
    ctrl = load(control)
    start = monotonic()
    spec = load(folder / "setup.json")
    if spec["control"] != digest(ctrl):
        raise ValueError("Unmatched model")
    n = len(ctrl["member"])
    out.mkdir(exist_ok=False)
    inputs = (
        map(json.loads, sys.stdin) if stream else load(folder / "manifest.json")["rows"]
    )
    with (
        ProcessPoolExecutor(workers) as pool,
        (out / "fits.jsonl").open("x") as fit,
        (out / "check.jsonl").open("x") as check,
    ):
        pending = []
        seen = set()

        def collect(job):
            r = job.result()
            j = r["index"]
            if j in seen or not 0 <= j < n:
                raise ValueError("Repeated entry")
            seen.add(j)
            for dest, k in ((fit, "train"), (check, "check")):
                dest.write(
                    json.dumps(
                        dict(index=j, poses=r[k], source=r["source"]), allow_nan=False
                    )
                    + "\n"
                )
            if len(seen) in (1, 10, n) or len(seen) % 200 == 0:
                fit.flush()
                check.flush()
                print(len(seen), n, "s", round(monotonic() - start, 1), flush=True)

        for r in inputs:
            pending.append(pool.submit(score, (kit, control, folder, r)))
            if len(pending) >= 3 * workers:
                collect(pending.pop(0))
        for f in pending:
            collect(f)
    if len(seen) != n:
        raise ValueError("Incomplete results")
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            setup=digest(spec),
            config=poses.CONFIG_SHA256,
            writer=sha(control.with_name("scoring.json")),
            serializer=sha(reseal.__file__),
            evaluator=sha(poses.__file__),
            protocol=sha(protocol.__file__),
            fits=sha(out / "fits.jsonl"),
            check=sha(out / "check.jsonl"),
            workers=workers,
            wall=monotonic() - start,
        ),
    )


def read(folder, table, rows, *, check=False):
    from .samples import require

    meta = load(folder / "manifest.json")
    suffix = "check" if check else "fits"
    file = folder / (suffix + ".jsonl")
    require(
        meta["source"] == sha(__file__)
        and meta["setup"] == digest(load(table / "setup.json"))
        and meta[suffix] == sha(file)
        and meta["config"] == CONFIG
        and meta["serializer"] == sha(reseal.__file__)
        and meta["writer"] == sha(table.parent / "ephemeris/scoring.json")
        and meta["evaluator"] == EVALUATOR
        and meta["protocol"] == PROTOCOL,
        "Different evaluation",
    )
    with file.open() as f:
        data = sorted(map(json.loads, f), key=lambda r: r["index"])
    require(
        [r["index"] for r in data] == list(range(len(rows)))
        and [r["source"] for r in data] == [r["sha256"] for r in rows],
        "Wrong poses",
    )
    return data, digest(meta)


CONFIG = "72e8ae64aab94a3d3c3ac533aca0fe93840e9837c22a599c9490b332c637c998"
EVALUATOR = "e975b780085d40be6c91f72c4912a113ec0cfc3b01d687a588fe9cc1d475bd06"
PROTOCOL = "3b8a6ac95d8c66bfb2b1e3271b15491203c75959bd566e28dc5e41ba150c0401"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "control", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--stream", action="store_true")
    run(**vars(p.parse_args()))
