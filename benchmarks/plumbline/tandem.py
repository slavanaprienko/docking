"""Measure frozen profiles and GNINA default on the same CPU for every case.

The independent benchmark supplies the exact GNINA command builder. This
module has no access to the experimental poses or the outcome ledgers.
The timing process can run without the packages used for evaluation.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from hashlib import sha256
from itertools import permutations
import json
import multiprocessing
import os
from pathlib import Path
import runpy
from time import perf_counter

from benchmarks.box import clock
from benchmarks.box.arena import problems
from benchmarks.pareto.run import THREAD_VARS, molecule
from benchmarks.pareto.stage import PANELS, sha
from . import clock as measured
from .__main__ import PROFILES, settings

GNINA = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"
LAUNCH = "f2e60450be8d6c964509e7b5f82e0378b7a0691b51da63fbf80548650e91b894"
TIMEOUT = 300


@lru_cache(maxsize=1)
def command_builder(path):
    if sha(path) != LAUNCH:
        raise ValueError("Unexpected benchmark launcher")
    return runpy.run_path(str(path))["engine_command"]


def schedule(models):
    """Cycle through all orders on the registered, hash-shuffled case list."""
    if not 1 <= len(models) <= 3 or len(set(models)) != len(models):
        raise ValueError("Expected one to three distinct profiles")
    if any(k not in PROFILES or k == "gnina" for k in models):
        raise ValueError("Invalid paired profile")
    # Rotate the first position within each class of cyclic permutations.
    # A partial cycle of all 24 permutations then remains balanced by slot.
    orders = []
    for tail in permutations(models):
        seq = ("gnina", *tail)
        orders.extend(seq[i:] + seq[:i] for i in range(len(seq)))
    return orders


def gnina(row, *, launcher, tools, folder, libraries):
    panel, key, source = row
    out = folder / panel
    temporary = out / key
    temporary.mkdir()
    center, size = json.loads((source / "box.json").read_bytes())
    cmd = command_builder(launcher)(
        "ensemble", tools, source, source, temporary, center, size
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.update({k: "1" for k in THREAD_VARS})
    if libraries:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, libraries))
    start = clock.stamp()
    record, _ = measured.launch(cmd, env, TIMEOUT)
    record.update(panel=panel, case=key, cpu=clock.CPU, started=start, methods={})
    sdf = temporary / "out.sdf"
    if not record.get("error"):
        try:
            content = sdf.read_text()
            blocks = content.split("$$$$\n")
            if not 1 <= len(blocks) - 1 <= 9 or blocks[-1].strip():
                raise ValueError("Invalid pose count")
            first = molecule(blocks[0] + "$$$$\n")
            saved = out / "first" / (key + ".sdf")
            sdf.rename(saved)
            record["candidates"] = len(blocks) - 1
            record["methods"]["first"] = dict(
                sha256=sha(saved),
                pose=sha256(first.encode()).hexdigest(),
                selected=list(range(len(blocks) - 1)),
            )
        except (OSError, ValueError):
            record["error"] = "invalid-sdf"
    (out / (key + ".json")).write_text(
        json.dumps(record, sort_keys=True, allow_nan=False)
    )
    return panel, key, record.get("error")


def trial(job, *, methods, orders, control):
    index, row = job
    failures = []
    for name in orders[index % len(orders)]:
        if os.sched_getaffinity(0) != {clock.CPU}:
            raise RuntimeError("A worker lost CPU affinity")
        if name == "gnina":
            result = gnina(row, **control)
        else:
            args, count = methods[name]
            result = measured.trial(row, args=args, coefficients=count)
        if result[2]:
            failures.append((name, *result))
    return failures


def run(args):
    orders = schedule(args.models)
    tools, launcher = args.tools.resolve(), args.launcher.resolve()
    if sha(tools / "gnina") != GNINA:
        raise ValueError("Unexpected GNINA binary")
    command_builder(launcher)
    rows = problems(args.inputs.resolve(), PANELS, args.limit)
    if not rows or not hasattr(os, "sched_getaffinity"):
        raise ValueError("The paired study requires cases and Linux CPU affinity")
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=False)
    methods, protocols = {}, {}
    for name in args.models:
        cfg = settings(name)
        cfg.inputs, cfg.output = args.inputs, base / name
        cfg.workers, cfg.limit, cfg.timeout = args.workers, args.limit, TIMEOUT
        cfg.weights = args.weights / cfg.weights.name
        if cfg.force:
            cfg.force = args.weights / cfg.force.name
        _, record = measured.prepare(cfg, rows)
        methods[name] = cfg, record["coefficients"]
        protocols[name] = record
    common = {
        k: record[k]
        for k in (
            "methods",
            "lanes",
            "started",
            "threads",
            "modes",
            "seed",
            "timeout",
            "processor",
            "panels",
            "rows",
            "platform",
        )
    }
    common.update(
        identity={"binary": GNINA, "launcher": LAUNCH},
        engine="ensemble",
        orders=orders,
        models=args.models,
    )
    folder = base / "gnina"
    for panel in PANELS:
        (folder / panel / "first").mkdir(parents=True)
    (folder / "study.json").write_text(json.dumps(common, sort_keys=True))
    control = dict(
        tools=tools,
        launcher=launcher,
        folder=folder,
        libraries=[p.resolve(strict=True) for p in args.libraries],
    )
    worker = partial(trial, methods=methods, orders=orders, control=control)
    context = multiprocessing.get_context("spawn")
    cpus = context.Queue()
    for cpu in common["lanes"]:
        cpus.put(cpu)
    start = perf_counter()
    failures = dict.fromkeys(orders[0], 0)
    with ProcessPoolExecutor(
        args.workers, mp_context=context, initializer=clock.init, initargs=(cpus,)
    ) as pool:
        for i, errors in enumerate(pool.map(worker, enumerate(rows)), 1):
            for entry in errors:
                failures[entry[0]] += 1
                print(*entry, flush=True)
            if i <= 5 or i % 25 == 0 or i == len(rows):
                print(
                    i, len(rows), round(perf_counter() - start, 2), failures, flush=True
                )
            if i == 12 and max(failures.values()) > 6:
                raise RuntimeError("Most initial commands for one method failed")
    for name, (cfg, _) in methods.items():
        if measured.identity(cfg.weights, cfg.force) != protocols[name]["identity"]:
            raise ValueError("Changed Plumbline configuration")
    if sha(tools / "gnina") != GNINA or sha(launcher) != LAUNCH:
        raise ValueError("Control changed during the study")
    if rows != problems(args.inputs.resolve(), PANELS, args.limit):
        raise ValueError("Inputs changed during the study")
    for name in orders[0]:
        (base / name / "finished").write_text(str(len(rows)))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("launcher", type=Path)
    p.add_argument("tools", type=Path)
    p.add_argument("models", choices=tuple(PROFILES), nargs="+")
    p.add_argument("--libraries", type=Path, nargs="*", default=[])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="Pilot only, cases per panel")
    run(p.parse_args())
