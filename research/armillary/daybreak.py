"""Daybreak. Recount new first poses in the frozen Headwaters environment.

Use one descriptor-free scoring worker. A geometry failure already fails
the joint endpoint. Every pose that could pass must have a physical verdict.
Only byte-identical predictions for one case may reuse a previous decision.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from hashlib import sha256
import json

import numpy as np
from rdkit import Chem, rdBase
from docking.tributary.output import as_sdf
from research.tributary.kit import Training, load, write, sha, digest
from research.rapids import channel
from . import umbra, capsule


def check(t, base, folder):
    ctrl = load(base / "ephemeris/control.json")
    book = load(folder / "manifest.json")
    rows = book["rows"]
    names = book["names"]
    if not (
        book["source"]
        == sha(Path(__file__).with_name(folder.name.split("-")[0] + ".py"))
        and ctrl["data"] == t.provenance() == book["training"]
        and book["control"] == digest(ctrl)
        and book["frozen"] == digest(rows)
        and [r["index"] for r in rows] == list(range(len(t.ids)))
        and book["baseline"] in names
        and len(names) == len(set(names)) == len(book["models"])
        and set(names) == set(book["models"])
        and all(0 < book["models"][k] <= 4096 for k in names)
        and all(
            r["positions"] == len(names) and r["fold"] == ctrl["member"][i]
            for i, r in enumerate(rows)
        )
    ):
        raise ValueError("Changed first poses")
    stamp = dict(
        predictions=digest(book),
        code=sha(__file__),
        evaluator=umbra.EVALUATOR,
        protocol=umbra.PROTOCOL,
        config=umbra.CONFIG,
        distances=sha(channel.__file__),
        writer=sha(base / "ephemeris/scoring.json"),
        serializer=sha(umbra.__file__),
    )
    return book, stamp


def evaluate(task):
    from docking_benchmarks.poses import score_pose

    kit, base, folder, row, at = task
    t, ctrl, judge = umbra.state(kit, base / "ephemeris/control.json")
    i = row["index"]
    key = t.ids[i]
    query, _ = t.targets.molecule(t.inputs(key)[1])
    target = Chem.MolFromMolBlock(
        t.data.read(key, "truth.sdf").decode(), sanitize=False, removeHs=False
    )
    xyz = capsule.get(folder, row)["xyz"]
    d = np.asarray(channel.measured(target, query, xyz))
    if len(d) != row["positions"] or not np.isfinite(d).all():
        raise ValueError("Invalid geometry")
    cache = {}
    answers = []
    with TemporaryDirectory() as tmp:
        root = None
        for j, (coord, r) in enumerate(zip(xyz, d, strict=True)):
            data = as_sdf(query, coord, engine="keystone").encode()
            fingerprint = sha256(data).hexdigest()
            if fingerprint == ctrl["expected"][i]:
                answers.append([float(r), -1])
                continue
            if j == at:
                raise ValueError("Wrong baseline")
            if r > 2.001:
                answers.append([float(r), None])
                continue
            if fingerprint not in cache:
                if root is None:
                    root = t.data.extract(key, Path(tmp) / "case", labels=True)
                out = root / "proposal.sdf"
                out.write_bytes(data)
                result = score_pose(judge, root, out, root / "truth.sdf")
                fail = sum(
                    1 << k for k, v in enumerate(result["flags"].values()) if not v
                )
                if len(result["flags"]) != 20 or result["joint"] != (
                    not fail and result["geometry"]
                ):
                    raise ValueError("Wrong verdict")
                cache[fingerprint] = (result["rmsd"], fail)
            actual, flags = cache[fingerprint]
            if (
                actual is None
                or abs(actual - r) > 0.001
                or (actual <= 2.0) != (r <= 2.0)
            ):
                raise ValueError(f"Unmatched RMSD in case {i}")
            answers.append([float(actual), flags])
    return dict(index=i, source=row["sha256"], answers=answers, physical=len(cache))


def run(kit, base, folder, out, workers, seeds):
    from docking_benchmarks import poses, protocol

    with Training(kit) as t:
        book, stamp = check(t, base, folder)
    if (
        sha(poses.__file__) != stamp["evaluator"]
        or sha(protocol.__file__) != stamp["protocol"]
        or poses.CONFIG_SHA256 != stamp["config"]
        or rdBase.rdkitVersion != "2024.09.1"
    ):
        raise ValueError("Wrong scoring environment")
    poses.make_evaluator()
    out.mkdir(exist_ok=False)
    write(out / "setup.json", stamp)
    at = book["names"].index(book["baseline"])
    seen = set()
    count = 0
    rows = book["rows"]
    start = monotonic()
    file = out / "progress.jsonl"
    with file.open("x") as fp:

        def add(result):
            nonlocal count
            i = result["index"]
            if (
                i in seen
                or i < 0
                or i >= len(rows)
                or result["source"] != rows[i]["sha256"]
            ):
                raise ValueError("Mismatched result row")
            seen.add(i)
            count += result["physical"]
            fp.write(json.dumps(result, allow_nan=False) + "\n")
            fp.flush()
            if len(seen) % 100 == 0 or len(seen) in (1, 10, len(rows)):
                print(
                    len(seen),
                    len(rows),
                    count,
                    round(monotonic() - start, 1),
                    flush=True,
                )

        for seed in seeds:
            if load(seed / "setup.json") != stamp:
                raise ValueError("Previous results were on different inputs")
            with (seed / "progress.jsonl").open() as f:
                for result in map(json.loads, f):
                    add(result)
        order = sorted(
            (r for r in rows if r["index"] not in seen), key=lambda r: -r["seconds"]
        )
        with ProcessPoolExecutor(workers) as pool:
            jobs = [pool.submit(evaluate, (kit, base, folder, r, at)) for r in order]
            for fut in as_completed(jobs):
                add(fut.result())
    if len(seen) != len(rows):
        raise ValueError("Missing pose")
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            results=sha(file),
            physical=count,
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def filecheck(meta, rows, records):
    if (
        sum(r["physical"] for r in records) != meta["physical"]
        or len(records) != len(rows)
        or any(
            r["index"] != i
            or r["source"] != rows[i]["sha256"]
            or len(r["answers"]) != rows[i]["positions"]
            for i, r in enumerate(records)
        )
    ):
        raise ValueError("Missing or duplicated scores")


def summarize(kit, base, folder, out, train, dest):
    from . import verify, outcomes, sundial
    from .samples import STUDY
    from research.keystone import sheet

    with Training(kit) as t:
        book, stamp = check(t, base, folder)
        prior = load(STUDY / "decision.json")["scores"]["truss"]["score"]
        controls, _ = verify.checked(t, train / "truss-pb", None, expected=prior)
        masks = sheet.masks(t)
    meta = load(out / "manifest.json")
    if meta["source"] != stamp or meta["results"] != sha(out / "progress.jsonl"):
        raise ValueError("Incorrect source")
    with (out / "progress.jsonl").open() as fp:
        records = sorted(map(json.loads, fp), key=lambda v: v["index"])
    rows = book["rows"]
    filecheck(meta, rows, records)
    at = book["names"].index(book["baseline"])
    success = []
    strict = []
    for row, old in zip(records, controls, strict=True):
        ref = old["evaluations"]["truss"]
        pairs = row["answers"]
        if pairs[at][1] != -1:
            raise ValueError("Baseline was not reproduced")
        for j, (d, mask) in enumerate(pairs):
            if mask == -1:
                if abs(ref["rmsd"] - d) > 0.001 or (d <= 2) != ref["geometry"]:
                    raise ValueError("Different orientation")
                pairs[j] = [ref["rmsd"], int(bool(ref["failed"]))]
        dist, hit = sundial.decode(pairs)
        if hit[at] != ref["hit"]:
            raise ValueError("Different control")
        success.append(hit)
        strict.append(hit & (dist <= 1.0))
    valid = np.stack(success)
    one = np.stack(strict)
    baseline = valid[:, at]
    choices = {name: [j] * len(rows) for j, name in enumerate(book["names"])}
    models = {k: dict(count=book["models"][k]) for k in choices}
    decision = dict(
        code=book["source"],
        models=models,
        choices=choices,
        coordinates=digest(book),
        predictions=digest(choices),
    )
    results = {}
    for j, name in enumerate(book["names"]):
        r = verify.measure(masks, baseline, valid[:, j], one[:, j])
        r["qualifies"] = bool(verify.qualify(r))
        results[name] = r
    write(base / (dest + ".json"), decision)
    write(
        base / "analysis" / (dest + ".json"),
        dict(
            results=results,
            input=digest(decision),
            source=digest(meta),
            groups={
                k: np.column_stack((np.bincount(g), fold)).tolist()
                for k, (_, g, fold) in masks.items()
            },
        ),
    )
    outcomes.describe(results)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seeds", nargs="*", type=Path, default=[])
    p.add_argument("--analysis", nargs=2, metavar=("TRAIN", "NAME"))
    a = p.parse_args()
    if a.analysis:
        summarize(a.kit, a.base, a.folder, a.out, Path(a.analysis[0]), a.analysis[1])
    else:
        run(a.kit, a.base, a.folder, a.out, a.workers, a.seeds)
