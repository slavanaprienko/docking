"""Replay independent command invocations on predetermined training-only samples."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np

from docking.tributary import chemistry, output
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_case, read_jobs, machine
from . import budgets, pose

THREADS = ("OMP", "OPENBLAS", "MKL", "BLIS", "NUMEXPR", "VECLIB_MAXIMUM")
INPUTS = ("protein.pdb", "query.sdf", "box.json")
N_RANDOM = 160


def panel(t):
    by_group = {}
    cross = [i for i in t.ids if t.data.rows[i]["task"] == "cross"]
    for i in sorted(cross, key=lambda v: digest(["Quartz/groups", v])):
        by_group.setdefault(t.data.rows[i]["group"], i)
    sample = sorted(cross, key=lambda v: digest(["Quartz/pooled", v]))[:N_RANDOM]
    return dict(groups=sorted(by_group.values()), random=sample)


def stage(t, root, folder):
    requests, lineage = budgets.verified(t, root)
    src = root / "budgets"
    meta = load(src / "manifest.json")
    rows = read_jobs(src)
    if (
        meta["jobs_sha256"] != digest(rows)
        or meta["source"] != sha(budgets.__file__)
        or meta["settings"] != budgets.SEARCH
        or tuple(meta["names"]) != budgets.PROFILES
        or any(meta[k] != v for k, v in lineage.items())
    ):
        raise ValueError("Unregistered predictions")
    groups = panel(t)
    sample = set().union(*groups.values())
    models = {}
    commands = []
    for r, row in zip(requests, rows, strict=True):
        if row["id"] != r.key or row["fold"] != r.fold:
            raise ValueError("Training assignments changed")
        if r.key not in sample:
            continue
        weights = dict(score=r.rank.tolist(), force=r.force.tolist())
        path = folder / f"fold-{r.fold}.json"
        if r.fold not in models:
            write(path, weights)
            models[r.fold] = digest(weights)
        if digest(weights) != models[r.fold]:
            raise ValueError("Multiple fits for a fold")
        base = folder / str(len(commands))
        base.mkdir()
        data = t.inputs(r.key)
        mol = chemistry.prepare(*data).mol
        files = [base / name for name in INPUTS]
        for f, blob in zip(files, data, strict=True):
            f.write_bytes(blob)
        expected = read_case(src, row)["xyz"]
        for name, pt in zip(budgets.PROFILES, expected, strict=True):
            out = base / (name + ".sdf")
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "research.quartz.pose",
                name,
                path,
                *files,
                out,
            ]
            commands.append((r.key, name, cmd, output.as_sdf(mol, pt, engine="jade")))
    if len(commands) != len(budgets.PROFILES) * len(sample):
        raise ValueError("Incomplete replay panel")
    # Mix all methods and inputs so no method is reserved for an idle machine.
    commands.sort(key=lambda x: digest(["Quartz/order", x[0], x[1]]))
    return commands, groups, digest(meta), models


def one(job, env):
    key, name, cmd, expected = job
    start = perf_counter()
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
    dt = perf_counter() - start
    if cmd[-1].read_text() != expected:
        raise ValueError(f"Command did not reproduce the {name} prediction")
    return dict(id=key, profile=name, seconds=dt)


def summarize(results, groups, profiles):
    table = {}
    by_id = {(r["id"], r["profile"]): r["seconds"] for r in results}
    if len(by_id) != len(results) or len(by_id) != len(profiles) * len(
        set().union(*groups.values())
    ):
        raise ValueError("Incomplete timing roster")
    for group, ids in groups.items():
        elapsed = np.array([[by_id[i, name] for i in ids] for name in profiles])
        if not np.all(np.isfinite(elapsed) & (elapsed > 0)):
            raise ValueError("Invalid timing")
        rng = np.random.default_rng(17)
        sample = rng.integers(len(ids), size=(10000, len(ids)))
        means = elapsed[:, sample].mean(2)
        base = means[list(profiles).index("jade")]
        table[group] = {}
        for j, (name, d) in enumerate(zip(profiles, elapsed, strict=True)):
            table[group][name] = dict(
                n=len(ids),
                mean=float(d.mean()),
                median=float(np.median(d)),
                p90=float(np.quantile(d, 0.90)),
                mean_interval=np.quantile(means[j], [0.025, 0.975]).tolist(),
                speed_ratio=float(
                    elapsed[list(profiles).index("jade")].mean() / d.mean()
                ),
                ratio_interval=np.quantile(base / means[j], [0.025, 0.975]).tolist(),
            )
    return table


def run(kit, root, out, workers, smoke):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("KIT", "WORK", "PYTHONPATH", "SCORER_SOURCE", "SCORER_PYTHON")
    }
    for key in THREADS:
        env[
            key + "_NUM_THREADS"
            if key != "VECLIB_MAXIMUM"
            else "VECLIB_MAXIMUM_THREADS"
        ] = "1"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    with TemporaryDirectory() as work:
        with Training(kit) as t:
            jobs, groups, source, models = stage(t, root, Path(work))
            data = t.provenance()
        if smoke:
            chosen = jobs[0][0]
            jobs = [j for j in jobs if j[0] == chosen]
            groups = {"smoke": [chosen]}
        results = []
        start = perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for n, row in enumerate(ex.map(partial(one, env=env), jobs), 1):
                results.append(row)
                if n % 100 == 0:
                    print(n, len(jobs), round(perf_counter() - start, 2), flush=True)
    summary = summarize(results, groups, budgets.PROFILES)
    cpus = Path("/proc/cpuinfo")
    cpu = platform.processor()
    if cpus.exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpus.read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    for label, s in summary.items():
        print(label, {k: round(v["mean"], 3) for k, v in s.items()})
    if not smoke:
        write(out.with_suffix(".private.json"), results)
        write(
            out,
            dict(
                data=data,
                source=sha(__file__),
                program=sha(pose.__file__),
                model_digests=models,
                predictions=source,
                seconds=summary,
                pool=digest(groups),
                machine=machine(),
                cpu=cpu,
                parallel=workers,
                threads=1,
                commands=len(results),
                observations=digest(results),
                matched_sdf=len(results),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--smoke", action="store_true")
    run(**vars(p.parse_args()))
