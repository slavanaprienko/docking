"""Pin physical checks for all adjusted proposals and separate their labels.

No learning code in this module. At completion, save two disjoint streams.
A downstream fitting program verifies and reads only the inner stream.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import json
import multiprocessing as mp

import numpy as np
from rdkit import Chem, rdBase

from docking.tributary.output import as_sdf
from research.tributary.kit import Training, sha, digest, load, write
from research.rapids import channel
from . import umbra, capsule


def source(book):
    return dict(
        code=sha(__file__),
        generator=sha(Path(__file__).with_name("zenith.py")),
        distances=sha(channel.__file__),
        serializer=sha(umbra.__file__),
        evaluator=umbra.EVALUATOR,
        protocol=umbra.PROTOCOL,
        config=umbra.CONFIG,
        archive=digest(book),
        rdkit="2024.09.1",
    )


def evaluate(job):
    from docking_benchmarks.poses import score_pose

    kit, base, record = job
    t, ctrl, judge = umbra.state(kit, base / "ephemeris/control.json")
    i = record["index"]
    key = t.ids[i]
    query, _ = t.targets.molecule(t.inputs(key)[1])
    truth = Chem.MolFromMolBlock(
        t.data.read(key, "truth.sdf").decode(), sanitize=False, removeHs=False
    )
    data = capsule.get(base / "zenith", record)
    points, fit, ids = (data[k] for k in ("xyz", "fit", "ids"))
    if not (
        len(points) == len(fit) == len(ids) == record["poses"]
        and fit.dtype.kind == "b"
        and fit.sum() == record["train"]
        and record["fold"] == ctrl["member"][i]
        and len(set(ids)) == len(ids)
    ):
        raise ValueError("Unmatched poses")
    distances = channel.measured(truth, query, points)
    if not np.isfinite(distances).all() or min(distances) < 0:
        raise ValueError("Missing distance")
    result = {"fit": [], "check": []}
    seen = {}
    with TemporaryDirectory() as tmp:
        root = None
        for xyz, r, j, learning in zip(points, distances, ids, fit, strict=True):
            actual = float(r)
            fail = None
            if r <= 2.001:
                block = as_sdf(query, xyz, engine="keystone").encode()
                if block not in seen:
                    if root is None:
                        root = t.data.extract(key, Path(tmp) / "case", labels=True)
                    path = root / "proposal.sdf"
                    path.write_bytes(block)
                    out = score_pose(judge, root, path, root / "truth.sdf")
                    mask = sum(
                        1 << k for k, v in enumerate(out["flags"].values()) if not v
                    )
                    if len(out["flags"]) != 20 or out["joint"] != (
                        mask == 0 and out["geometry"]
                    ):
                        raise ValueError("Invalid physical verdict")
                    seen[block] = out["rmsd"], mask
                actual, fail = seen[block]
                if (
                    actual is None
                    or not np.isfinite(actual)
                    or abs(actual - r) > 0.001
                    or (actual <= 2) != (r <= 2)
                ):
                    raise ValueError("Mismatch after serialization")
            result["fit" if learning else "check"].append([int(j), actual, fail])
    return dict(index=i, source=record["sha256"], physical=len(seen), **result)


def run(kit, base, out, workers, seeds):
    from docking_benchmarks import poses, protocol

    book = load(base / "zenith/manifest.json")
    stamp = source(book)
    if (
        sha(poses.__file__) != stamp["evaluator"]
        or sha(protocol.__file__) != stamp["protocol"]
        or poses.CONFIG_SHA256 != stamp["config"]
        or rdBase.rdkitVersion != stamp["rdkit"]
    ):
        raise ValueError("Incorrect scorer")
    poses.make_evaluator()
    rows = book["rows"]
    with Training(kit) as t:
        if not (
            book["source"]["training"] == t.provenance()
            and book["source"]["code"] == stamp["generator"]
            and digest(rows) == book["frozen"]
            and [r["index"] for r in rows] == list(range(len(t.ids)))
        ):
            raise ValueError("Changed geometry source")
    start = monotonic()
    out.mkdir(exist_ok=False)
    write(out / "setup.json", stamp)
    stored = {}
    count = 0
    file = out / "progress.jsonl"
    with file.open("x") as writer:

        def add(row):
            nonlocal count
            i = row["index"]
            if (
                i in stored
                or not 0 <= i < len(rows)
                or row["source"] != rows[i]["sha256"]
            ):
                raise ValueError("Wrong or duplicate source")
            stored[i] = row
            count += row["physical"]
            writer.write(json.dumps(row, allow_nan=False) + "\n")
            writer.flush()
            if len(stored) in (1, 10, len(rows)) or len(stored) % 100 == 0:
                print(
                    len(stored),
                    len(rows),
                    count,
                    round(monotonic() - start, 1),
                    flush=True,
                )

        for path in seeds:
            if load(path / "setup.json") != stamp:
                raise ValueError("Changed evaluation")
            with (path / "progress.jsonl").open() as f:
                for r in map(json.loads, f):
                    add(r)
        order = sorted(
            (r for r in rows if r["index"] not in stored), key=lambda r: -r["seconds"]
        )
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            tasks = [pool.submit(evaluate, (kit, base, r)) for r in order]
            for task in as_completed(tasks):
                add(task.result())
    if len(stored) != len(rows):
        raise ValueError("Missing cases")
    for role in ("fit", "check"):
        data = [stored[i][role] for i in range(len(rows))]
        path = out / (role + ".json")
        write(path, data)
        write(
            out / (role + "-source.json"),
            dict(
                source=stamp, role=role, labels=sha(path), entries=sum(map(len, data))
            ),
        )
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            progress=sha(file),
            count=count,
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def read(base, s, *, check=False):
    role = "check" if check else "fit"
    folder = base / "zodiac"
    meta = load(folder / (role + "-source.json"))
    path = folder / (role + ".json")
    if (
        meta["role"] != role
        or meta["source"] != source(load(base / "zenith/manifest.json"))
        or meta["labels"] != sha(path)
    ):
        raise ValueError("Unverified outcomes")
    data = load(path)
    index = np.flatnonzero(s.held == check)
    ids = s.grid[index, :9].ravel()
    ids = ids[ids >= 0]
    labels = [p for row in data for p in row]
    if not (
        len(data) == len(s.check)
        and len(labels) == len(ids) == meta["entries"]
        and np.array_equal(ids, [r[0] for r in labels])
    ):
        raise ValueError("Wrong pose exclusions")
    d = np.full(len(s.y), np.nan)
    y = np.full(len(s.y), -1, np.int8)
    for j, r, mask in labels:
        if not (
            np.isfinite(r)
            and r >= 0
            and (
                (mask is None and r > 2.001)
                or (type(mask) is int and 0 <= mask < 1 << 20)
            )
        ):
            raise ValueError("Unverified physical outcome")
        d[j] = r
        y[j] = int(r <= 2.0 and mask == 0)
    if np.isfinite(d).sum() != len(ids) or (y >= 0).sum() != len(ids):
        raise ValueError("Unrecognized membership")
    return d, y, digest(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seeds", nargs="*", type=Path, default=[])
    run(**vars(p.parse_args()))
