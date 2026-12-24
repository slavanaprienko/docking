"""Measure nine-output Trim commands on the processor used by each external case.

The scheduler accepts a CSV containing only panel, case and logical_cpu. Inputs
and pocket markers are verified before launch. No reference poses are opened.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

from .companion import EXTRA
from . import run
from .stage import PANELS, sha
from .study import COLD, read, require

# Complete the public profile × budget grid and retain the registered controls.
GRID = tuple(f"{kind}{divisor}" for kind in run.PATHS for divisor in run.BUDGET)
METHODS = (*GRID, *(code for code in COLD if code.endswith("-box")), "v015")
# Four settings selected for the Linux binary and aromatic checks before the
# measurement campaign. Keep this immutable when changing the shipping presets.
CHECK_SETTINGS = ("s32", "q16", "n4", "w1")
ALL = (*PANELS, *EXTRA)
FIELDS = ["panel", "case", "logical_cpu"]

CLOCK_SHA = "3f2ef0e82885bea615c2dc1140a69590a49b7b3230d19434e2500a4607db783b"


@lru_cache(maxsize=1)
def timer(path):
    """Use the independent runner for the clock, process group and 300 s limit."""
    root = path.resolve()
    source = root / "docking_benchmarks/run.py"
    require(sha(source) == CLOCK_SHA, "Use the pinned independent CPU runner")
    sys.path.insert(0, str(root))
    try:
        from docking_benchmarks import run as clock
    finally:
        sys.path.pop(0)
    require(Path(clock.__file__).resolve() == source and clock.TIMEOUT == 300, "Unexpected CPU runner")
    return clock


def lanes_from_public(root):
    """Extract processor assignments from an independent checkout's published CSVs."""
    from .study import independent_roster
    independent_roster(root)
    from docking_benchmarks.leaderboard.model import REGISTRY, Leaderboard
    from docking_benchmarks.leaderboard.matched import published

    board = published(Leaderboard(root.resolve(), REGISTRY))
    for panel in ALL:
        data = board.sites if panel == "astex-sites" else board
        for row in data.study[panel].rows:
            yield panel, row["case"], int(row["logical_cpu"])


def lanes_from_worker(root):
    """Read the assignment from raw execution metadata before verification."""
    for panel in ALL:
        for path in sorted((root / panel / "runs").glob("*/*/result.json")):
            meta = json.loads(path.read_text())
            require(meta["target"] == path.parent.parent.name, "Lane receipt mismatch")
            yield panel, meta["target"], int(meta["logical_cpu"])


def save_lanes(rows, path):
    values = defaultdict(list)
    for panel, key, cpu in rows:
        values[panel, key].append(cpu)
    require(len(values) == 3628 and set(k[0] for k in values) == set(ALL), "Missing lane assignments")
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for (panel, key), cpus in sorted(values.items()):
            require(len(set(cpus)) == 1 and len(cpus) == 5, "Case did not use one CPU across five methods")
            writer.writerow([panel, key, cpus[0]])


def requests(inputs, markers, extra):
    data = run.cases(inputs, markers)
    manifest = json.loads((extra / "sha256.json").read_text())
    require(len(manifest) == 504, "Wrong number of companion markers")
    seen = set()
    for panel, size in EXTRA.items():
        root = inputs / panel
        spec = json.loads((root / "panel.json").read_text())
        files = spec["sha256"]
        require(spec["panel"] == panel and sha(root / "roster.csv") == files["roster.csv"], "Bad roster")
        roster = list(read(root / "roster.csv"))
        require(len(roster) == size, "Wrong companion roster size")
        for row in roster:
            key = row["target"]
            require(row["status"] == "included" and (panel, key) not in seen, "Unexpected companion case")
            seen.add((panel, key))
            sub = Path("inputs") / key
            for name in ("query.sdf", "protein.pdb", "box.json"):
                require(sha(root / sub / name) == files[str(sub / name)], "Changed companion input")
            label = f"{panel}/{key}.sdf"
            marker = None if panel == "redocking" else extra / label
            if marker:
                require(sha(marker) == manifest[label], "Changed companion marker")
            data.append((panel, key, root / sub, marker))
    return data


def first_pose(text):
    count = text.count("$$$$")
    require(1 <= count <= 9 and text.rstrip().endswith("$$$$"), "Malformed pose list")
    block = text.split("$$$$", 1)[0] + "$$$$\n"
    run.molecule(block)
    return count, block


def command(source, marker, method, dest):
    args = run.arguments(source.resolve(), marker.resolve() if marker else None, method, dest)
    args[args.index("--modes") + 1] = "9"
    return [*args, "--seed", "17"]


def measure(options, case, method, cpu):
    panel, key, source, marker = case
    began = run.stamp()
    executable, root = sys.executable, run.ROOT
    if method == "v015":
        executable, root = options.legacy_python, options.legacy_root
    with TemporaryDirectory(prefix="trim-nine-") as tmp:
        dest = Path(tmp) / "results"
        args = command(source, marker, method, dest)
        clock = timer(options.benchmark)
        logfile = Path(tmp) / "log"
        status, error, seconds = clock.timed_command(
            [str(executable), str(root / "bin/docking"), *args], root, clock.environment(), logfile)
        record = dict(status=status, seconds=seconds, cpu=cpu, started=began, files={}, poses=0)
        if status:
            log = (error or "") + (logfile.read_text(errors="replace") if logfile.exists() else "")
            if (dest / "scores.tsv").exists():
                log += (dest / "scores.tsv").read_text()
            record["error"] = log[-600:]
            return record
        report = json.loads((dest / "run.json").read_text())
        profile, budget, box = run.recipe(method)
        expected = json.loads((source / "box.json").read_text())
        require(report["docked"] == report["requested"] == report["threads"] == 1
                and report["modes"] == 9 and report["seed"] == 17 and report["fender"]
                and report["rosette"] == (marker is not None and not box)
                and report.get("profile") == profile and report["search_budget"] == budget,
                f"Wrong command for {panel}/{key}/{method}")
        require(all(abs(a-b) < 1e-7 for i, field in enumerate(("center", "size"))
                    for a, b in zip(report[field], expected[i], strict=True)), "Changed search box")
        output = dest / "poses/ligand-1-poses.sdf"
        written, block = first_pose(output.read_text())
        target = options.out / "predictions" / panel / method / (key + ".sdf")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(block)
        # Keep the entire list in the private archive for later shortlist diagnostics.
        poses = options.out / "shortlists" / panel / method / (key + ".sdf")
        poses.parent.mkdir(parents=True, exist_ok=True)
        poses.write_bytes(output.read_bytes())
        record.update(run=report, poses=written, files={method: sha(target)}, list_sha256=sha(poses))
        return record


def lane(cpu, rows, opts):
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
        require(os.sched_getaffinity(0) == {cpu}, "Processor pinning failed")
    fails = 0
    for index, case in enumerate(sorted(rows, key=lambda r: run.order("/".join(r[:2]))), 1):
        panel, key = case[:2]
        dest = opts.out / "receipts" / panel / (key + ".json")
        dest.parent.mkdir(exist_ok=True, parents=True)
        methods = sorted(opts.treatments, key=lambda name: run.order(f"nine/{panel}/{key}/{name}"))
        if opts.resume and dest.exists():
            calls = json.loads(dest.read_text())
            require(list(calls) == methods and all(r["cpu"] == cpu for r in calls.values()), "Invalid resume")
        else:
            calls = {method: measure(opts, case, method, cpu) for method in methods}
            temp = dest.with_suffix(".partial")
            temp.write_text(json.dumps(calls, allow_nan=False) + "\n")
            temp.replace(dest)
        errors = sum(call["status"] != 0 for call in calls.values())
        fails += errors
        print(run.stamp(), cpu, index, len(rows), panel, key, errors, flush=True)
    return len(rows), fails


def evaluate_clock(args):
    for var in run.THREAD_VARS:
        os.environ[var] = "1"
    if "v015" in args.treatments:
        require(args.legacy_python and args.legacy_root, "Supply a separate 0.15 environment and checkout")
        args.legacy_python = args.legacy_python.absolute()
        args.legacy_root = args.legacy_root.resolve()
        require(args.legacy_python.is_file() and args.legacy_root != run.ROOT
                and (args.legacy_root / "bin/docking").is_file(), "Invalid legacy build")
    require(len(set(args.treatments)) == len(args.treatments), "Duplicate method")
    assigned = {}
    for row in read(args.lanes):
        require(list(row) == FIELDS, "Only case IDs and CPU lanes belong in the assignment table")
        key = row["panel"], row["case"]
        require(key not in assigned, "Repeated CPU assignment")
        assigned[key] = int(row["logical_cpu"])
    data = requests(args.inputs, args.markers, args.extra_markers)
    require(assigned.keys() == {r[:2] for r in data}, "Incomplete CPU assignments")
    available = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [None]
    cpus = sorted(set(assigned.values()))
    if args.remap:
        require(1 <= args.remap <= len(available), "Specify an available CPU count")
        remap = {cpu: available[i % args.remap] for i, cpu in enumerate(cpus)}
    else:
        require(set(cpus) <= set(available), "CPU IDs unavailable here, specify --remap for another host")
        remap = {cpu: cpu for cpu in cpus}
    if args.sample:
        require(args.sample > 0, "Use a positive sample size")
        data = sorted(data, key=lambda item: run.order("/".join(item[:2])))[:args.sample]
    batches = defaultdict(list)
    for item in data:
        batches[remap[assigned[item[:2]]]].append(item)
    spec = dict(cold=True, modes=9, shadow=[], treatments=args.treatments, cpu=run.cpu_model(),
                timer_sha256=CLOCK_SHA, timeout_seconds=timer(args.benchmark).TIMEOUT,
                lanes_sha256=sha(args.lanes), remap=args.remap, workers=len(batches), cases=len(data),
                site_sha256=sha(args.markers / "sha256.json"), extra_sha256=sha(args.extra_markers / "sha256.json"),
                python=platform.python_version(), per_panel=0,
                panel_sha256={p: sha(args.inputs / p / "panel.json") for p in ALL})
    meta = args.out / "study.json"
    if args.resume:
        prior = json.loads(meta.read_text())
        require(all(prior[k] == v for k, v in spec.items()), "Incompatible resume")
    else:
        args.out.mkdir(parents=True)
        meta.write_text(json.dumps(dict(spec, started=run.stamp()), indent=2) + "\n")
        (args.out / "lanes.csv").write_bytes(args.lanes.read_bytes())
    handled = failures = 0
    with ProcessPoolExecutor(len(batches), mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(lane, cpu, part, args) for cpu, part in batches.items()]
        for job in as_completed(jobs):
            size, lost = job.result()
            handled += size
            failures += lost
    require(handled == len(data), "Incomplete nine-pose workload")
    print(f"Finished {handled} cases with {failures} failed calls")
    (args.out / "finished").write_text(run.stamp() + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    lanes = actions.add_parser("lanes", help="Keep the case and processor assignment only")
    group = lanes.add_mutually_exclusive_group(required=True)
    group.add_argument("--published", type=Path, help="Path to the independent benchmark repository")
    group.add_argument("--runs", type=Path, help="Raw run directory from the external CPU suite")
    lanes.add_argument("output", type=Path)
    clock = actions.add_parser("time", help="Time one complete command per case on its assigned CPU")
    for key in ("inputs", "markers", "extra_markers", "lanes", "out"):
        clock.add_argument(key, type=Path)
    clock.add_argument("--benchmark", type=Path, required=True,
                       help="Independent benchmark root with the pinned docking_benchmarks/run.py")
    clock.add_argument("--legacy-root", type=Path)
    clock.add_argument("--legacy-python", type=Path)
    clock.add_argument("--treatments", choices=METHODS, nargs="+", default=list(METHODS))
    clock.add_argument("--remap", type=int, help="Reassign the original lane blocks to N available processors")
    clock.add_argument("--sample", type=int, help="Smoke test only. Full runs omit this option")
    clock.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.action == "lanes":
        rows = lanes_from_public(args.published) if args.published else lanes_from_worker(args.runs)
        save_lanes(rows, args.output)
    else:
        evaluate_clock(args)


if __name__ == "__main__":
    main()
