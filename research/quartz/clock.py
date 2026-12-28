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
from . import budgets, chorus, pose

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


def predictions(t, root, method, name, profiles):
    requests, lineage = method.verified(t, root)
    src = root / name
    meta = load(src / "manifest.json")
    rows = read_jobs(src)
    if (
        meta["jobs_sha256"] != digest(rows)
        or meta["source"] != sha(method.__file__)
        or meta["settings"] != method.SEARCH
        or tuple(meta["names"]) != profiles
        or any(meta[k] != v for k, v in lineage.items())
    ):
        raise ValueError("Unregistered predictions")
    return requests, rows, digest(meta)


def selector_input(t, src, module, profiles):
    header = load(src / "manifest.json")
    choices = read_jobs(src)
    fits = load(src / "models.json")
    if not (
        header["data"] == t.provenance()
        and header["source"] == sha(module.__file__)
        and header["jobs_sha256"] == digest(choices)
        and header["models"] == digest(fits)
        and tuple(header["names"]) == ("jade", *profiles)
    ):
        raise ValueError("Unverified selector records")
    models = {}
    for fold, (fit, check) in enumerate(t.folds, 1):
        f = fits[str(fold)]
        entries = f.get("weights")
        if entries is None:
            entries = {n: rec["coefficients"] for n, rec in f["models"].items()}
        if (
            f["fit"] != digest(fit)
            or f["check"] != digest(check)
            or set(entries) != set(profiles)
        ):
            raise ValueError("Incorrect selector fold")
        models[fold] = entries
    return choices, models, digest(header)


def stage(t, root, folder, expanded=False):
    requests, rows, stamp = predictions(t, root, budgets, "budgets", budgets.PROFILES)
    stamps = {"budgets": stamp}
    profiles = budgets.PROFILES
    if expanded:
        from . import selector, duel

        extended, extra, stamps["chorus"] = predictions(
            t, root, chorus, "chorus", chorus.METHODS
        )
        choices, fits, stamps["choose"] = selector_input(
            t, root / "choose", selector, pose.MULTI
        )
        others, paired, stamps["duel"] = selector_input(
            t, root / "duel", duel, pose.PAIRED
        )
        profiles = pose.PROFILES
        for a, b, c, d, e in zip(
            requests, extended, extra, choices, others, strict=True
        ):
            if not (
                a.fold == b.fold == c["fold"] == d["fold"] == e["fold"]
                and a.key == b.key == c["id"] == d["id"] == e["id"]
                and np.array_equal(a.rank, b.rank)
                and np.array_equal(a.force, b.force)
            ):
                raise ValueError("Different fits for matched inputs")
    groups = panel(t)
    sample = set().union(*groups.values())
    models = {}
    commands = []
    for idx, (r, row) in enumerate(zip(requests, rows, strict=True)):
        if row["id"] != r.key or row["fold"] != r.fold:
            raise ValueError("Training assignments changed")
        if r.key not in sample:
            continue
        weights = dict(score=r.rank.tolist(), force=r.force.tolist())
        path = folder / f"fold-{r.fold}.json"
        if r.fold not in models:
            write(path, weights)
            models[r.fold] = digest(weights)
            if expanded:
                for name, values in {**fits[r.fold], **paired[r.fold]}.items():
                    write(
                        folder / f"{name}-{r.fold}.json",
                        dict(**weights, selector=values),
                    )
        if digest(weights) != models[r.fold]:
            raise ValueError("Multiple fits for a fold")
        base = folder / str(len(commands))
        base.mkdir()
        data = t.inputs(r.key)
        mol = chemistry.prepare(*data).mol
        files = [base / name for name in INPUTS]
        for f, blob in zip(files, data, strict=True):
            f.write_bytes(blob)
        expected = read_case(root / "budgets", row)["xyz"]
        if expanded:
            comparison = read_case(root / "chorus", extra[idx])["xyz"]
            if not np.array_equal(
                expected[budgets.PROFILES.index("jade")], comparison[0]
            ):
                raise ValueError("Mismatched baseline")
            selected = read_case(root / "choose", choices[idx])["xyz"]
            duels = read_case(root / "duel", others[idx])["xyz"]
            if not all(np.array_equal(comparison[0], x[0]) for x in (selected, duels)):
                raise ValueError("Changed orientation control")
            expected = np.concatenate(
                [expected, comparison[1:], selected[1:], duels[1:]]
            )
        for name, pt in zip(profiles, expected, strict=True):
            out = base / (name + ".sdf")
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "research.quartz.pose",
                name,
                folder / f"{name}-{r.fold}.json" if name in pose.SELECTORS else path,
                *files,
                out,
            ]
            commands.append((r.key, name, cmd, output.as_sdf(mol, pt, engine="jade")))
    if len(commands) != len(profiles) * len(sample):
        raise ValueError("Incomplete replay panel")
    # Mix all methods and inputs so no method is reserved for an idle machine.
    commands.sort(key=lambda x: digest(["Quartz/order", x[0], x[1]]))
    return commands, groups, stamps, models, profiles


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


def run(kit, root, out, workers, smoke, expanded=False):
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
            jobs, groups, source, models, profiles = stage(
                t, root, Path(work), expanded
            )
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
    summary = summarize(results, groups, profiles)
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
    p.add_argument("--expanded", action="store_true")
    run(**vars(p.parse_args()))
