"""Confirm that Fan writes the evaluated shortlist and retains Jade's top pose."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np

from docking.tributary import chemistry
from research.tributary.audit import roster, require
from research.tributary.kit import Training, load, digest, sha, write
from research.tributary.sample import read_case
from . import fan, clock, pools, shortlist, witness

METHODS = {"jade": ("distinct", 1), "score": ("score", 9), "distinct": ("distinct", 9)}


def verify_case(job):
    req, row, control = job
    system, xyz, x = pools.inputs(req)
    model = fan.Fan(req.rank, req.force)
    result = model.place(system, xyz, x)
    expected = read_case(req.root / "lists", row)["xyz"][
        witness.lists(row)["moved_distinct"]
    ]
    reference = read_case(req.root / "paired-ring", control)["xyz"][0]
    if (
        not np.array_equal(result, expected)
        or not np.array_equal(result[0], reference)
        or req.key != row["id"]
        or req.key != control["id"]
        or req.fold != row["fold"]
    ):
        raise ValueError("Unexpected shortlist or first pose")
    return dict(poses=len(result), key=req.key, positions=digest(result.tolist()))


def check(t, root, workers):
    requests, evidence = pools.roster(t, root)
    header = load(root / "lists/manifest.json")
    old = load(root / "paired-ring/manifest.json")
    proof = load(root / "witness.json")
    require(
        header["source"] == sha(shortlist.__file__)
        and proof["input"] == digest(header)
        and proof["source"] == sha(witness.__file__)
        and all(header[k] == v for k, v in evidence.items()),
        "different shortlist source",
    )
    choices = roster(t, root / "lists", header)
    first = roster(t, root / "paired-ring", old)
    jobs = zip(requests, choices, first, strict=True)
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as ex:
        records = list(ex.map(verify_case, jobs, chunksize=6))
    require([r["key"] for r in records] == t.ids, "incomplete Fan replay")
    stats = {}
    for task in ("cross", "redock"):
        counts = Counter(
            r["poses"] for r in records if t.data.rows[r["key"]]["task"] == task
        )
        stats[task] = dict(
            cases=sum(counts.values()),
            histogram={str(k): v for k, v in counts.items()},
            poses=sum(k * v for k, v in counts.items()),
        )
    print("Verified exact coordinates in", len(records), "cases", stats)
    return (
        requests,
        choices,
        dict(
            sample=digest(records),
            witness=digest(proof),
            baseline=digest(old),
            counts=stats,
            first_identical=len(records),
        ),
    )


def commands(t, root, tmp, requests, choices):
    subsets = clock.panel(t)
    active = set().union(*subsets.values())
    jobs = []
    for r, row in zip(requests, choices, strict=True):
        if r.key not in active:
            continue
        work = tmp / str(len(jobs))
        work.mkdir()
        inputs = t.inputs(r.key)
        mol = chemistry.prepare(*inputs).mol
        files = [work / n for n in clock.INPUTS]
        for f, b in zip(files, inputs, strict=True):
            f.write_bytes(b)
        coeff = tmp / f"fold-{r.fold}.json"
        weights = dict(score=r.rank.tolist(), force=r.force.tolist())
        if not coeff.exists():
            write(coeff, weights)
        require(load(coeff) == weights, "changed fit")
        positions = read_case(root / "lists", row)["xyz"]
        starts = witness.lists(row)
        for key, (policy, limit) in METHODS.items():
            expected = positions[starts["moved_" + policy][:limit]]
            out = work / (key + ".sdf")
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "research.quartz.fan",
                "--weights",
                coeff,
                "--protein",
                files[0],
                "--query",
                files[1],
                "--box",
                files[2],
                "--limit",
                str(limit),
                "--policy",
                policy,
                "--out",
                out,
            ]
            jobs.append((r.key, key, cmd, fan.records(mol, expected)))
    require(len(jobs) == len(active) * len(METHODS), "missing timed cases")
    jobs.sort(key=lambda r: digest(["Quartz/fan", r[0], r[1]]))
    return jobs, subsets


def run(kit, root, out, workers):
    with Training(kit) as t, TemporaryDirectory() as tmp:
        requests, choices, proof = check(t, root, workers)
        jobs, subsets = commands(t, root, Path(tmp), requests, choices)
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            require(os.environ.get(k) == "1", "set one CPU thread")
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("KIT", "WORK", "SCORER_PYTHON", "SCORER_SOURCE", "PYTHONPATH")
        }
        start = perf_counter()
        results = []
        with ThreadPoolExecutor(max_workers=10) as ex:
            for j, row in enumerate(ex.map(partial(clock.one, env=env), jobs), 1):
                results.append(row)
                if j % 100 == 0:
                    print(j, len(jobs), round(perf_counter() - start, 1))
        rates = clock.summarize(results, subsets, tuple(METHODS))
        for name, entries in rates.items():
            print(name, {n: round(r["mean"], 4) for n, r in entries.items()})
        write(out.with_suffix(".private.json"), results)
        write(
            out,
            dict(
                **proof,
                data=t.provenance(),
                program=sha(fan.__file__),
                source=sha(__file__),
                seconds=rates,
                threads=1,
                parallel=10,
                observations=digest(results),
                matched_sdf=len(results),
                pool=digest(subsets),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
