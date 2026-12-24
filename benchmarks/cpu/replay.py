"""Replay Trim on frozen inputs, or time paired 0.13/0.14 CLI calls on one CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from queue import Queue
import shutil
import signal
import subprocess
import sys
import time

if __package__:
    from .prepare_replay import REPLAY_COUNTS, token
else:
    from prepare_replay import REPLAY_COUNTS, token


TIMEOUT = 300


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def manifest(root):
    rows = json.loads((root / "roster.json").read_text())
    identities = set()
    for row in rows:
        panel, key = token(row["panel"]), token(row["key"])
        if (panel, row["site"]) not in REPLAY_COUNTS or (panel, key) in identities:
            raise ValueError(f"Invalid or duplicate roster case {panel}/{key}")
        identities.add((panel, key))
        source = root / "inputs" / panel / key
        names = ("protein.pdb", "query.sdf", "site.sdf" if row["site"] else "box.json")
        if not all((source / name).is_file() for name in names):
            raise ValueError(f"Missing input for {panel}/{key}")
    return rows


def timing_subset(rows, count):
    """Select cases by identifier hash within each registered stratum, before inference."""
    selected = []
    for panel, site in REPLAY_COUNTS:
        pool = [row for row in rows if (row["panel"], row["site"]) == (panel, site)]
        pool.sort(key=lambda r: hashlib.sha256(f"17:{panel}:{r['key']}".encode()).digest())
        selected.extend(pool[:count])
    selected.sort(key=lambda r: hashlib.sha256(f"order:17:{r['panel']}:{r['key']}".encode()).digest())
    return selected


def command(release, source, target, row, *, baseline=False):
    location = ["--rosette", "--site", str(source / "site.sdf")]
    if not row["site"]:
        center, size = json.loads((source / "box.json").read_text())
        if len(center) != 3 or len(size) != 3 or not all(map(math.isfinite, [*center, *size])) or min(size) <= 0:
            raise ValueError(f"Invalid box for {row['panel']}/{row['key']}")
        location = ["--center", *map(str, center), "--size", *map(str, size)]
    if row["panel"] == "posebusters" and not baseline:
        location.append("--wide-rank")
    return [str(release / "bin/docking"), "cpu", "--threads", "1", "--seed", "17", "--modes", "9",
            "--search-budget", "full", "--timeout", str(TIMEOUT), *location,
            "--receptor", str(source / "protein.pdb"), "--ligand", str(source / "query.sdf"),
            "--out-dir", str(target)]


def environment():
    env = os.environ.copy()
    for name in ("PYTHONPATH", "DOCKING_RIGID_LIBRARY"):
        env.pop(name, None)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


@contextmanager
def case_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def preserve_interrupted(directory):
    entries = [directory / name for name in ("out", "log", "result.json.partial") if (directory / name).exists()]
    if entries:
        index = 1
        while (directory / f"interrupted-{index}").exists():
            index += 1
        previous = directory / f"interrupted-{index}"
        previous.mkdir()
        for entry in entries:
            entry.rename(previous / entry.name)


def stop_process(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_case(row, root, output, release, label, cpu, *, baseline=False):
    panel, key = row["panel"], row["key"]
    source = root / "inputs" / panel / key
    directory = output / "runs" / panel / key / label
    result_path = directory / "result.json"
    with case_lock(directory):
        if result_path.is_file():
            return json.loads(result_path.read_text())
        preserve_interrupted(directory)
        try:
            cmd = command(release, source, directory / "out", row, baseline=baseline)
        except (OSError, ValueError, TypeError) as exc:
            receipt = dict(panel=panel, target=key, engine=label, status=65, seconds=0.0, cpu=cpu,
                           command=[], timeout=TIMEOUT, missing=[], error=str(exc))
            write_json(result_path, receipt)
            return receipt
        if cpu is not None:
            cmd = ["taskset", "--cpu-list", str(cpu), *cmd]
        env = environment()
        error = None
        with (directory / "log").open("w") as log:
            start = time.monotonic()
            try:
                process = subprocess.Popen(cmd, cwd=release, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                try:
                    status = process.wait(timeout=TIMEOUT)
                except subprocess.TimeoutExpired:
                    stop_process(process)
                    status, error = 124, f"{TIMEOUT}-second invocation timeout"
                except BaseException:
                    stop_process(process)
                    raise
            except OSError as exc:
                status, error = 127, str(exc)
            seconds = time.monotonic() - start
        receipts = ("poses/ligand-1-poses.sdf", "ranking.jsonl", "scores.tsv", "run.json")
        missing = [name for name in receipts if not (directory / "out" / name).is_file()
                   or not (directory / "out" / name).stat().st_size]
        if status == 0 and missing:
            status, error = 70, "CLI succeeded without required output files"
        receipt = dict(panel=panel, target=key, engine=label, status=status, seconds=seconds, cpu=cpu,
                       command=cmd, timeout=TIMEOUT, missing=missing, error=error)
        write_json(result_path, receipt)
        return receipt


def available_cpus(workers, requested):
    if not hasattr(os, "sched_getaffinity"):
        if workers != 1 or requested:
            raise ValueError("CPU affinity and concurrent replay require Linux")
        return [None]
    allowed = sorted(os.sched_getaffinity(0))
    cpus = [int(value) for value in requested.split(",")] if requested else allowed[:workers]
    if len(cpus) != workers or len(set(cpus)) != workers or not set(cpus) <= set(allowed):
        raise ValueError("Use one distinct allowed CPU id per worker")
    if shutil.which("taskset") is None:
        raise ValueError("Linux replay requires taskset for CPU affinity")
    return cpus


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted input archive containing roster.json and inputs/")
    parser.add_argument("--release", type=Path, required=True, help="Built 0.14 source distribution with bin/docking")
    parser.add_argument("--output", type=Path, required=True, help="Directory for durable run receipts")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cpus", help="Comma-separated Linux CPU IDs, one per worker")
    parser.add_argument("--panel", choices=sorted({panel for panel, _ in REPLAY_COUNTS}), action="append")
    parser.add_argument("--limit", type=int, help="Run only the first N selected cases (smoke tests)")
    parser.add_argument("--baseline", type=Path, help="Built released v0.13.0 checkout for paired timing")
    parser.add_argument("--timing-per-stratum", type=int, default=10)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.timing_per_stratum < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Worker, limit and sample counts must be positive")
    if args.baseline and args.workers != 1:
        parser.error("Paired timing requires exactly one worker")
    root, release, output = args.root.resolve(), args.release.resolve(), args.output.resolve()
    baseline = args.baseline.resolve() if args.baseline else None
    for checkout in (release, baseline):
        if checkout is not None and not os.access(checkout / "bin/docking", os.X_OK):
            parser.error(f"Missing executable launcher: {checkout / 'bin/docking'}")
    cpus = available_cpus(args.workers, args.cpus)
    rows = manifest(root)
    if args.panel:
        rows = [row for row in rows if row["panel"] in args.panel]
    if baseline:
        rows = timing_subset(rows, args.timing_per_stratum)
    if args.limit is not None:
        rows = rows[:args.limit]
    output.mkdir(parents=True, exist_ok=True)
    plan = dict(input_root=str(root), release=str(release), baseline=str(baseline) if baseline else None,
                platform=platform.platform(), python=sys.version, cpus=cpus, roster=rows)
    plan_path = output / "campaign.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        parser.error("Output directory belongs to another replay plan")
    write_json(plan_path, plan)
    pool = Queue()
    for cpu in cpus:
        pool.put(cpu)

    def run(item):
        index, row = item
        cpu = pool.get()
        try:
            engines = [(release, "trim", False)]
            if baseline:
                engines = [(baseline, "trim013", True), (release, "trim014", False)]
                if index % 2:
                    engines.reverse()
            for checkout, label, old in engines:
                result = run_case(row, root, output, checkout, label, cpu, baseline=old)
                print(json.dumps({name: result[name] for name in ("panel", "target", "engine", "status", "seconds")}), flush=True)
        finally:
            pool.put(cpu)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        list(executor.map(run, enumerate(rows)))


if __name__ == "__main__":
    main()
