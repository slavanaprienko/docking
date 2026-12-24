"""Compare Trim search and scoring budgets. Inference never opens the answers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from .stage import PANELS, sha

ROOT = Path(__file__).resolve().parents[2]
BUDGET = {32: "thirtysecond", 16: "sixteenth", 8: "eighth", 4: "quarter", 2: "half", 1: "full"}
# q uses the compact site ranker, n also uses the neural votes, w allows Weft.
PATHS = {"q": "scout", "n": "cruise", "w": "deep"}
PANEL_SIZE = 2772
DEFAULT = "q32 q16 q4 n16 n4 w4 w1 q16-box w1-box".split()
THREAD_VARS = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "MKL_NUM_THREADS")
TRACE = None
CPU = None


def recipe(name):
    code = name.removesuffix("-box")
    if code not in {f"{kind}{k}" for kind in PATHS for k in BUDGET}:
        raise ValueError(f"Unknown treatment {name}")
    return PATHS[code[0]], BUDGET[int(code[1:])], name.endswith("-box")


def order(value):
    return hashlib.sha256(value.encode()).digest()


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def cases(inputs, markers, limit=0):
    # Verify the manifests before starting the timer or entering any worker.
    manifest = json.loads((markers / "sha256.json").read_text())
    seen = set()
    result = []
    for panel in PANELS:
        root = inputs / panel
        setup = json.loads((root / "panel.json").read_text())
        files = setup["sha256"]
        if setup["panel"] != panel or sha(root / "roster.csv") != files["roster.csv"]:
            raise ValueError(f"Invalid panel {panel}")
        with (root / "roster.csv").open() as f:
            rows = sorted(csv.DictReader(f), key=lambda row: order(panel + "/" + row["target"]))
        for i, row in enumerate(rows):
            key = row["target"]
            if row["status"] != "included" or (panel, key) in seen:
                raise ValueError(f"Unexpected case {panel}/{key}")
            seen.add((panel, key))
            sub = Path("inputs") / key
            path = root / sub
            for file in ("query.sdf", "box.json", "protein.pdb"):
                if sha(path / file) != files[str(sub / file)]:
                    raise ValueError(f"Input mismatch {panel}/{key}/{file}")
            name = f"{panel}/{key}.sdf"
            site = markers / name if name in manifest else None
            if site and sha(site) != manifest[name]:
                raise ValueError(f"Site mismatch {panel}/{key}")
            if not limit or i < limit:
                result.append((panel, key, path, site))
    if len(manifest) != 2229 or len(seen) != PANEL_SIZE:
        raise ValueError("Expected the corrected 2,772 cases with 2,229 markers")
    return sorted(result, key=lambda row: order("schedule/" + row[0] + "/" + row[1]))


def arguments(path, site, name, out):
    profile, budget, box = recipe(name)
    args = ["cpu", "--profile", profile, "--search-budget", budget,
            "--receptor", str(path / "protein.pdb"), "--ligand", str(path / "query.sdf"),
            "--threads", "1", "--modes", "1", "--out-dir", str(out)]
    if site is not None and not box:
        return args + ["--site", str(site)]
    center, size = json.loads((path / "box.json").read_text())
    return args + ["--center", *map(str, center), "--size", *map(str, size)]


def worker(queue, cold):
    global TRACE, CPU
    CPU = queue.get()
    if CPU is not None:
        os.sched_setaffinity(0, {CPU})
    if not cold:
        from .trace import Trace
        from docking.refine import accurate
        TRACE = Trace()
        accurate.check_models(ROOT / "benchmarks/weights/refinement", True)


def invoke(args, cold):
    if cold:
        start = perf_counter()
        task = subprocess.run([sys.executable, str(ROOT / "bin/docking"), *args],
                              capture_output=True, text=True)
        return task.returncode, perf_counter() - start, task.stderr
    from docking.cli import main
    TRACE.reset()
    err = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err):
        start = perf_counter()
        try:
            status = main(args)
        except SystemExit as exc:
            status = exc.code
        seconds = perf_counter() - start
    return status, seconds, err.getvalue()


def molecule(sdf):
    # The same pose may carry different titles, rank fields and energy annotations.
    lines = sdf.splitlines()
    end = lines.index("M  END")
    return "\n".join(["Trim", *lines[1:end+1], "$$$$", ""])


def record(path, site, name, destination, cold, shadow):
    start = stamp()
    with TemporaryDirectory(prefix="trim-measure-") as scratch:
        out = Path(scratch) / "output"
        status, seconds, log = invoke(arguments(path, site, name, out), cold)
        receipt = dict(started=start, cpu=CPU, status=status, seconds=seconds, files={},
                       stages={} if cold else TRACE.timings.copy())
        if status:
            if (out / "scores.tsv").exists():
                log += (out / "scores.tsv").read_text()
            receipt["error"] = log[-1000:]
            return receipt
        run = json.loads((out / "run.json").read_text())
        profile, budget, box = recipe(name)
        expected = json.loads((path / "box.json").read_text())
        if (run["requested"] != 1 or run["docked"] != 1 or run["profile"] != profile
                or run["search_budget"] != budget or run["threads"] != 1 or run["modes"] != 1
                or run["rosette"] != (site is not None and not box)
                or any(abs(a - b) > 1e-7 for i, field in enumerate(("center", "size"))
                       for a, b in zip(run[field], expected[i], strict=True))):
            raise ValueError(f"Inconsistent request for {path.name}/{name}")
        note = json.loads((out / "ranking.jsonl").read_text())
        receipt.update(run=run, info={k: note.get(k) for k in (
            "pool_size", "rescored_candidates", "selected", "spinnaker", "weft_conditioned",
            "rotors", "conditioning_fallback", "ensemble_original_rank", "ensemble_shortlist",
            "fender", "fallback")})
        poses = {}
        for folder, label in (("poses", name), ("baseline", name+"-archive"), ("before", name+"-raw")):
            sdf = (out / folder / "ligand-1-poses.sdf").read_text()
            if sdf.count("$$$$") != 1:
                raise ValueError("Expected one pose")
            poses[label] = sdf
        if shadow:
            extra, choices = TRACE.shadows(out)
            if molecule(extra.pop("all")) != molecule(poses[name]):
                raise ValueError("Replaying the selected vote changed coordinates")
            receipt["votes"] = choices
            for key, value in extra.items():
                poses[name+"-"+key] = molecule(value)
        for key, value in poses.items():
            target = destination / key / (path.name + ".sdf")
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_text(value)
            receipt["files"][key] = sha(target)
        return receipt


def group(case, options):
    panel, key, path, site = case
    target = options.out / "receipts" / panel / (key + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    pred = options.out / "predictions" / panel
    names = sorted(options.treatments, key=lambda t: order(f"{panel}/{key}/{t}"))
    records = {}
    for name in names:
        records[name] = record(path, site, name, pred, options.cold, name in options.shadow)
    temp = target.with_suffix(".partial")
    temp.write_text(json.dumps(records, allow_nan=False) + "\n")
    temp.rename(target)
    return panel, key, sum(x["status"] != 0 for x in records.values())


def cpu_model():
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def run(args):
    for var in THREAD_VARS:
        os.environ[var] = "1"
    requests = cases(args.inputs, args.markers, args.per_panel)
    cpus = (sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
            else [None] * (os.cpu_count() or 1))
    if not 1 <= args.workers <= len(cpus):
        raise ValueError("Use one worker per available logical CPU at most")
    spec = dict(treatments=args.treatments, shadow=args.shadow, cold=args.cold, per_panel=args.per_panel,
                cpu=cpu_model(), workers=args.workers, platform=platform.platform(),
                python=platform.python_version(), cases=len(requests),
                site_sha256=sha(args.markers / "sha256.json"),
                panel_sha256={panel: sha(args.inputs / panel / "panel.json") for panel in PANELS})
    descriptor = args.out / "study.json"
    if args.resume:
        previous = json.loads(descriptor.read_text())
        if any(previous[k] != v for k, v in spec.items()):
            raise ValueError("Cannot resume with a different study configuration")
        requests = [case for case in requests
                    if not (args.out / "receipts" / case[0] / (case[1]+".json")).exists()]
    else:
        args.out.mkdir(parents=True)
        descriptor.write_text(json.dumps(dict(spec, started=stamp()), indent=2) + "\n")
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    for cpu in cpus[:args.workers]:
        queue.put(cpu)
    with ProcessPoolExecutor(args.workers, initializer=worker, initargs=(queue, args.cold),
                             mp_context=ctx) as pool:
        jobs = [pool.submit(group, case, args) for case in requests]
        for i, future in enumerate(as_completed(jobs), 1):
            panel, key, failures = future.result()
            print(stamp(), i, panel, key, failures, flush=True)
    (args.out / "finished").write_text(stamp() + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("markers", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--per-panel", type=int, default=0, help="Use a fixed hash sample per panel (0 = full)")
    p.add_argument("--cold", action="store_true", help="Launch a fresh process for every invocation")
    p.add_argument("--treatments", nargs="+", default=DEFAULT)
    p.add_argument("--shadow", nargs="*", default=[], help="Save alternative neural head selections after timing")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (args.cold and args.shadow) or not set(args.shadow) <= set(args.treatments):
        p.error("Use shadow selections only on measured in-process treatments")
    if args.per_panel < 0 or len(set(args.treatments)) != len(args.treatments):
        p.error("Use a nonnegative sample size and distinct treatments")
    for name in args.treatments:
        recipe(name)
    run(args)


if __name__ == "__main__":
    main()
