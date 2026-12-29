"""Check every eligible outer pose. Reuse a Truss verdict only on identical SDF bytes.

The optional seed is a previously checked subset of these exact proposals.
Each row is independently resumable. The grade of the original control is
read from the signed-off training result only by the separate final recount.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from docking.tributary.output import as_sdf
from research.tributary.kit import load, write, sha, digest
from . import umbra, apogee, capsule


def one(job):
    from docking_benchmarks.poses import score_pose

    kit, base, row, dist = job
    data, ctrl, judge = umbra.state(kit, base / "ephemeris/control.json")
    j = row["index"]
    k = data.ids[j]
    entry = capsule.get(base / "azimuth", row)
    held = entry["fold"] == row["held"]
    xyz = entry["xyz"][held]
    if row["held"] != ctrl["member"][j] or len(xyz) != len(dist):
        raise ValueError("Wrong outer predictions")
    q, _ = data.targets.molecule(data.inputs(k)[1])
    prior = ctrl["expected"][j]
    cache = {}
    results = []
    with TemporaryDirectory() as tmp:
        root = None
        for slot, (x, r) in enumerate(zip(xyz, dist, strict=True)):
            if r > 2.001 and slot != row["choice"]:
                results.append([r, None])
                continue
            sdf = as_sdf(q, x, engine="keystone").encode()
            code = sha256(sdf).hexdigest()
            if code == prior:
                results.append([r, -1])
                continue
            if slot == row["choice"]:
                raise ValueError("Different Truss coordinates")
            if code not in cache:
                if root is None:
                    root = data.data.extract(k, Path(tmp) / "case", labels=True)
                out = root / "prediction.sdf"
                out.write_bytes(sdf)
                v = score_pose(judge, root, out, root / "truth.sdf")
                if (
                    len(v["flags"]) != 20
                    or v["rmsd"] is None
                    or (v["joint"] != (v["geometry"] and all(v["flags"].values())))
                ):
                    raise ValueError("Invalid physical check")
                cache[code] = (
                    v["rmsd"],
                    sum(
                        1 << n for n, flag in enumerate(v["flags"].values()) if not flag
                    ),
                )
            d, mask = cache[code]
            if abs(d - r) > 0.001 or (d <= 2) != (r <= 2):
                raise ValueError("Different recovered geometry")
            results.append([d, mask])
    return dict(index=j, source=row["sha256"], poses=results)


def run(kit, base, out, workers, seeds=()):
    from docking_benchmarks import poses, protocol

    poses.make_evaluator()
    start = monotonic()
    folder = base / "azimuth"
    book = load(folder / "manifest.json")
    records, proof = apogee.data(base, check=True)
    rows = book["rows"]
    seen = set()
    if (
        sha(poses.__file__) != umbra.EVALUATOR
        or sha(protocol.__file__) != umbra.PROTOCOL
    ):
        raise ValueError("Unexpected scoring library")
    setup = dict(
        table=digest(book),
        geometry=proof,
        source=sha(__file__),
        checks=sha(umbra.__file__),
        scoring=sha(base / "ephemeris/scoring.json"),
        evaluator=sha(poses.__file__),
        config=poses.CONFIG_SHA256,
        protocol=sha(protocol.__file__),
    )
    out.mkdir(exist_ok=False)
    write(out / "setup.json", setup)

    def emit(f, result):
        i = result["index"]
        if (
            i in seen
            or result["source"] != rows[i]["sha256"]
            or len(result["poses"]) != len(records[i]["poses"])
        ):
            raise ValueError("Unmatched result")
        f.write(json.dumps(result, allow_nan=False) + "\n")
        f.flush()
        seen.add(i)

    dest = out / "verdicts.jsonl"
    with dest.open("x") as f:
        for seed in seeds:
            for v in map(json.loads, seed.open()):
                emit(f, v)
        print("Reused", len(seen), flush=True)
        sequence = load(base / "orrery/manifest.json")["rows"]
        queue = sorted(
            (j for j in range(len(rows)) if j not in seen),
            key=lambda j: -sequence[j]["seconds"],
        )
        with ProcessPoolExecutor(workers) as pool:
            jobs = [
                pool.submit(one, (kit, base, rows[j], records[j]["poses"]))
                for j in queue
            ]
            for fut in as_completed(jobs):
                emit(f, fut.result())
                if len(seen) % 100 == 0 or len(seen) == len(rows):
                    print(
                        len(seen), len(rows), round(monotonic() - start, 1), flush=True
                    )
    if len(seen) != len(rows):
        raise ValueError("Incomplete panel")
    write(
        out / "manifest.json",
        dict(**setup, verdicts=sha(dest), wall=monotonic() - start, workers=workers),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--seeds", type=Path, nargs="*", default=[])
    run(**vars(p.parse_args()))
