"""Time box-only and reference-guided commands and seal the poses from each.

Interleave matched commands on the same logical CPU for each input. Launch a
clean interpreter for every case, including preprocessing, search, model
loading, selection, physical repair, and file writing in the elapsed time.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.pareto.run import THREAD_VARS, arguments, cases, molecule, order, recipe
from benchmarks.pareto.stage import PANELS, sha


@dataclass(frozen=True)
class Trial:
    name: str
    settings: str
    root: Path


def trial(value):
    name, settings, folder = value.split("=", 2)
    if not re.fullmatch("[a-zA-Z][a-zA-Z0-9_-]*", name):
        raise ValueError("Name each command with a simple identifier")
    if recipe(settings)[0] is None:
        raise ValueError("Name a current Trim configuration")
    root = Path(folder).resolve(strict=True)
    if not (root / "bin/docking").is_file():
        raise ValueError("Expected a checkout containing the docking executable")
    return Trial(name, settings, root)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def source_identity(root):
    """Identify the code and model data without requiring the measured Linux binaries."""
    paths = (
        "bin/docking",
        "docking/refine/tiller.json",
        "benchmarks/run.py",
        "benchmarks/dock_shortlist.py",
        "benchmarks/pose_ranking/archive.py",
        "benchmarks/pose_ranking/history.py",
    )
    hashes = {p: sha(root / p) for p in paths}
    for d, pattern in (("docking", "*.py"), ("benchmarks/weights", "*")):
        items = [(str(f.relative_to(root)), sha(f)) for f in sorted((root / d).rglob(pattern)) if f.is_file()]
        if not items:
            raise ValueError("Incomplete engine tree")
        hashes[d] = sha256(json.dumps(items).encode()).hexdigest()
    return hashes


def identity(root):
    hashes = source_identity(root)
    for p in (root / "build/docking-pose-archive", *sorted((root / "build").glob("libdocking-rigid.*"))):
        hashes[str(p.relative_to(root))] = sha(p)
    return hashes


CPU = None


def init(queue):
    global CPU
    CPU = queue.get()
    if CPU is not None:
        os.sched_setaffinity(0, {CPU})


def usage():
    stats = resource.getrusage(resource.RUSAGE_CHILDREN)
    return stats.ru_utime + stats.ru_stime


def launch(item, source, dest, env, timeout, reference, modes):
    expected = json.loads((source / "box.json").read_text())
    profile, budget, box = recipe(item.settings)
    guided = reference is not None and not box
    with TemporaryDirectory(prefix="trim-") as directory:
        out = Path(directory) / "run"
        options = arguments(source, reference if guided else None, item.settings, out)
        options[options.index("--modes") + 1] = str(modes)
        command = [sys.executable, str(item.root / "bin/docking"), *options]
        record = dict(started=stamp(), cpu=CPU, guided=guided, methods={})
        before = usage()
        start = perf_counter()
        try:
            task = subprocess.run(command, cwd=item.root, env=env, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            record.update(error="timeout", seconds=perf_counter() - start, cpu_seconds=usage() - before)
            return record
        record.update(seconds=perf_counter() - start, cpu_seconds=usage() - before, status=task.returncode)
        if task.returncode:
            record["error"] = "engine"
            record["stderr_sha256"] = sha256(task.stderr).hexdigest()
            return record
        r = json.loads((out / "run.json").read_text())
        if (
            r["requested"] != 1
            or r["docked"] != 1
            or r["threads"] != 1
            or r["modes"] != modes
            or r["profile"] != profile
            or r["seed"] != 17
            or r["search_budget"] != budget
            or bool(r["rosette"]) != guided
            or any(
                abs(a - b) > 1.0e-7
                for i, k in enumerate(("center", "size"))
                for a, b in zip(r[k], expected[i], strict=True)
            )
        ):
            raise ValueError("The command departed from the registered protocol")
        note = json.loads((out / "ranking.jsonl").read_text())
        sdf = (out / "poses/ligand-1-poses.sdf").read_text()
        if not (1 <= sdf.count("$$$$") == len(note["selected"]) <= modes):
            raise ValueError("Prediction and selection counts disagree")
        dest.write_text(sdf)
        block = molecule(sdf.split("$$$$", 1)[0] + "$$$$\n")
        record["methods"]["first"] = dict(
            selected=list(map(int, note["selected"])),
            sha256=sha(dest),
            pose=sha256(block.encode()).hexdigest(),
        )
        record["versions"] = r["versions"]
        record["models"] = r["models"]
        record["archive"] = r["archive_binary_sha256"]
        record["library"] = r["refinement_library_sha256"]
        for name in (
            "rotors",
            "weft_conditioned",
            "box_selector",
            "fallback",
            "pool_size",
            "ensemble_original_rank",
        ):
            if name in note:
                record[name] = note[name]
        return record


def compare(row, *, trials, output, timeout, modes):
    panel, key, source, reference = row
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update({name: "1" for name in THREAD_VARS})
    env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    sequence = sorted(trials, key=lambda t: order(f"{panel}/{key}/{t.name}"))
    failed = []
    for i, item in enumerate(sequence):
        folder = output / item.name / panel
        record = launch(item, source, folder / "first" / (key + ".sdf"), env, timeout, reference, modes)
        record.update(panel=panel, case=key, order=i)
        if "error" in record:
            failed.append((item.name, panel, key, record["error"]))
        (folder / (key + ".json")).write_text(json.dumps(record, sort_keys=True, allow_nan=False))
    return failed


def cpu_name():
    proc = Path("/proc/cpuinfo")
    if proc.exists():
        for row in proc.read_text().splitlines():
            key, _, value = row.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor()


def run(args):
    if not 1 <= args.workers or args.timeout <= 0 or (args.limit is not None and args.limit <= 0):
        raise ValueError("Use positive workers, timeout and case limits")
    lanes = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [None]
    if args.workers > len(lanes) or len({t.name for t in args.trial}) != len(args.trial):
        raise ValueError("Use distinct commands and one worker per available logical CPU")
    if args.references:
        rows = cases(args.inputs.resolve(), args.references.resolve(), args.limit)
    else:
        if any(not recipe(t.settings)[2] for t in args.trial):
            raise ValueError("Provide the reference ligand folder for reference-guided trials")
        from .arena import problems

        rows = [(*r, None) for r in problems(args.inputs.resolve(), PANELS, args.limit)]
    args.output.mkdir(exist_ok=False, parents=True)
    state = dict(
        methods=["first"],
        modes=args.modes,
        references=sha(args.references / "sha256.json") if args.references else None,
        seed=17,
        threads=1,
        timeout=args.timeout,
        started=stamp(),
        processor=cpu_name(),
        hostname_arch=platform.machine(),
        platform=platform.system(),
        python=platform.python_version(),
        lanes=lanes[: args.workers],
        rows=[[p, k] for p, k, _, _ in rows],
        panels={k: sha(args.inputs / k / "panel.json") for k in PANELS},
    )
    builds = {root: identity(root) for root in {x.root for x in args.trial}}
    for t in args.trial:
        for panel in PANELS:
            (args.output / t.name / panel / "first").mkdir(parents=True)
        config = dict(state, settings=t.settings, identity=builds[t.root])
        (args.output / t.name / "study.json").write_text(json.dumps(config, sort_keys=True))
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    for cpu in lanes[: args.workers]:
        q.put(cpu)
    job = partial(compare, output=args.output, timeout=args.timeout, trials=args.trial, modes=args.modes)
    start = perf_counter()
    errors = 0
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init, initargs=(q,)) as pool:
        for i, failed in enumerate(pool.map(job, rows), 1):
            errors += len(failed)
            for f in failed:
                print(*f, flush=True)
            if i <= 4 or i % 100 == 0 or i == len(rows):
                print("Cases", i, "errors", errors, "seconds", round(perf_counter() - start, 2), flush=True)
            if i == 12 and errors > i * len(args.trial) / 2:
                raise RuntimeError("Most initial commands failed")
    for root, signature in builds.items():
        if identity(root) != signature:
            raise ValueError("The executable or model files changed during timing")
    for t in args.trial:
        (args.output / t.name / "finished").write_text(str(len(rows)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trial", type=trial, action="append", required=True, metavar="NAME=SETTINGS=ROOT")
    parser.add_argument("--references", type=Path, help="Verified co-crystallized ligands for guided runs")
    parser.add_argument("--modes", type=int, choices=(1, 9), default=9)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
