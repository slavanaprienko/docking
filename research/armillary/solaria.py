"""Partition Zodiac checks without changing the single-case evaluator.

An explicit partition file lists the indices and capsule hashes. This
makes it possible to reproduce a distributed allocation even if runtimes
differ on replay. Final merging uses the complete Zodiac checker.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
from time import monotonic

from rdkit import rdBase
from research.tributary.kit import Training, load, write, sha, digest
from . import zodiac


def partition(rows, cut):
    if not 0 < cut < len(rows) or [r["index"] for r in rows] != list(range(len(rows))):
        raise ValueError("Need a complete recording")
    order = sorted(rows, key=lambda r: -r["seconds"])
    return [[r["index"] for r in a] for a in (order[:cut], order[cut:])]


def plan(base, dest, cut):
    book = load(base / "zenith/manifest.json")
    parts = partition(book["rows"], cut)
    write(
        dest,
        dict(
            source=zodiac.source(book),
            parts=parts,
            cut=cut,
            counts=list(map(len, parts)),
        ),
    )


def shard(kit, base, plan, out, workers, part, seeds):
    from docking_benchmarks import poses, protocol

    start = monotonic()
    book = load(base / "zenith/manifest.json")
    cfg = load(plan)
    rows = book["rows"]
    stamp = zodiac.source(book)
    if not (
        cfg["source"] == stamp
        and cfg["parts"] == partition(rows, cfg["cut"])
        and len(rows) == sum(cfg["counts"])
        and book["frozen"] == digest(rows)
        and book["source"]["code"] == stamp["generator"]
        and sha(poses.__file__) == stamp["evaluator"]
        and sha(protocol.__file__) == stamp["protocol"]
        and poses.CONFIG_SHA256 == stamp["config"]
        and rdBase.rdkitVersion == stamp["rdkit"]
    ):
        raise ValueError("Incompatible partition")
    poses.make_evaluator()
    with Training(kit) as t:
        if t.provenance() != book["source"]["training"]:
            raise ValueError("Unexpected cases")
    ids = cfg["parts"][part]
    target = set(ids)
    seen = set()
    checks = 0
    out.mkdir(exist_ok=False)
    write(out / "setup.json", stamp)
    path = out / "progress.jsonl"
    with path.open("x") as f:

        def add(r):
            nonlocal checks
            i = r["index"]
            if i not in target or i in seen or r["source"] != rows[i]["sha256"]:
                raise ValueError("Wrong submission")
            checks += r["physical"]
            seen.add(i)
            f.write(json.dumps(r, allow_nan=False) + "\n")
            f.flush()
            if len(seen) % 100 == 0 or len(seen) in (1, 10, len(ids)):
                print(
                    len(seen),
                    len(ids),
                    checks,
                    round(monotonic() - start, 2),
                    flush=True,
                )

        for old in seeds:
            if load(old / "setup.json") != stamp:
                raise ValueError("Wrong seed")
            with (old / "progress.jsonl").open() as prior:
                for r in map(json.loads, prior):
                    if r["index"] in target:
                        add(r)
        jobs = [(kit, base, rows[i]) for i in ids if i not in seen]
        if jobs:
            with ProcessPoolExecutor(
                workers, mp_context=mp.get_context("fork")
            ) as pool:
                for fut in as_completed(
                    [pool.submit(zodiac.evaluate, j) for j in jobs]
                ):
                    add(fut.result())
    if seen != target:
        raise ValueError("Missing case")
    write(
        out / "completion.json",
        dict(
            plan=digest(cfg),
            part=part,
            code=sha(__file__),
            n=len(seen),
            sha256=sha(path),
            checks=checks,
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def merge(kit, base, plan, out, seeds):
    cfg = load(plan)
    if len(seeds) != len(cfg["parts"]):
        raise ValueError("Missing partition")
    for part, folder in enumerate(seeds):
        info = load(folder / "completion.json")
        if (
            info["sha256"] != sha(folder / "progress.jsonl")
            or info["code"] != sha(__file__)
            or info["plan"] != digest(cfg)
            or info["part"] != part
            or info["n"] != cfg["counts"][part]
        ):
            raise ValueError("Invalid partition scores")
    zodiac.run(kit, base, out, 1, seeds)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "plan"):
        p.add_argument(key, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--cut", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--part", type=int, choices=(0, 1))
    p.add_argument("--seeds", nargs="*", type=Path, default=[])
    a = p.parse_args()
    if a.cut:
        plan(a.base, a.plan, a.cut)
    elif a.part is None:
        merge(a.kit, a.base, a.plan, a.out, a.seeds)
    else:
        shard(a.kit, a.base, a.plan, a.out, a.workers, a.part, a.seeds)
