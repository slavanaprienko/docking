"""Measure fresh box-only commands and preserve the exact poses for separate scoring."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
from time import perf_counter

from benchmarks.box import clock
from benchmarks.box.arena import problems
from benchmarks.pareto.run import THREAD_VARS, molecule
from benchmarks.pareto.stage import PANELS, sha
from docking.plumbline.engine import BINARY, SAMPLING
from docking.plumbline.model import Score
from docking.plumbline.leeway import Leeway
from docking.plumbline.rank import RULES, rule, parameter_count
from docking.plumbline.spindrift import Drift
from docking.plumbline.undertow import CURRENTS
from docking.plumbline.bollard import BOX_POLICY, Wall
from docking.plumbline.archipelago import REPEATS, protocol, validate_grid
from docking.plumbline.weir import VARIANTS, protocol as coverage_protocol

ROOT = Path(__file__).resolve().parents[2]


def identity(weights, force=None):
    lib = list((ROOT / "build").glob("libdocking-rigid.*"))
    if len(lib) != 1:
        raise ValueError("Expected a single native contacts library")
    sources = sorted(
        p for d in ("docking", "benchmarks") for p in (ROOT / d).rglob("*.py")
    )
    return dict(
        search=sha(BINARY),
        library=sha(lib[0]),
        weights=sha(weights),
        forces=sha(force) if force else None,
        sources=sha256(
            json.dumps([(str(p.relative_to(ROOT)), sha(p)) for p in sources]).encode()
        ).hexdigest(),
    )


def launch(cmd, env, timeout):
    # Kill the child search process too if the interpreter times out.
    cpu, wall = clock.usage(), perf_counter()
    job = subprocess.Popen(
        cmd,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    error = None
    try:
        result, stderr = job.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(job.pid, signal.SIGKILL)
        result, stderr = job.communicate()
        error = "timeout"
    elapsed = perf_counter() - wall
    record = dict(
        seconds=elapsed, cpu_seconds=clock.usage() - cpu, status=job.returncode
    )
    if job.returncode or error:
        record.update(error=error or "engine", stderr_sha256=sha256(stderr).hexdigest())
    return record, result


def trial(row, *, args, coefficients):
    panel, key, source = row
    folder = args.output / panel
    dest = folder / "first" / (key + ".sdf")
    center, size = json.loads((source / "box.json").read_text())
    cmd = [
        sys.executable,
        "-m",
        "docking.plumbline",
        "--receptor",
        str(source / "protein.pdb"),
        "--ligand",
        str(source / "query.sdf"),
        "--center",
        *map(str, center),
        "--size",
        *map(str, size),
        "--seed",
        "17",
        "--modes",
        "9",
        "--budget",
        args.budget,
        "--sampling",
        args.sampling,
        "--weights",
        str(args.weights),
        "--out",
        str(dest),
    ]
    if args.spacing is not None:
        cmd.extend(["--spacing", str(args.spacing)])
    if args.current:
        cmd.extend(["--current", args.current])
    if args.repeats:
        cmd.extend(["--repeats", args.repeats])
    if args.coverage:
        cmd.extend(["--coverage", args.coverage])
    if args.fraction is not None:
        cmd.extend(["--fraction", str(args.fraction)])
    if args.shortlist is not None:
        cmd.extend(["--shortlist", str(args.shortlist)])
    if args.basin:
        cmd.extend(["--basin", args.basin])
    if args.drift:
        cmd.append("--drift")
    if args.strain_guard:
        cmd.append("--strain-guard")
    if args.cofactors:
        cmd.append("--cofactors")
    if args.force:
        cmd.extend(["--force", str(args.force), "--steps", str(args.steps)])
        if args.flexible:
            cmd.append("--flexible")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update({name: "1" for name in THREAD_VARS})
    env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    start = clock.stamp()
    record, output = launch(cmd, env, args.timeout)
    record.update(panel=panel, case=key, cpu=clock.CPU, started=start, methods={})
    if "error" not in record:
        note = json.loads(output)
        expected = dict(
            coefficients=coefficients,
            forces=args.force_count,
            total_parameters=args.total_count,
            steps=args.steps,
            flexible=args.flexible,
            basin=vars(rule(args.basin)) if args.basin else None,
            drift=vars(Drift()) if args.drift else None,
            center=center,
            size=size,
            budget=args.budget,
            spacing=args.spacing,
            current=vars(CURRENTS[args.current]) if args.current else None,
            fraction=args.fraction,
            strain_guard=args.strain_guard,
            wall=vars(Wall()) if args.cofactors else None,
            box_policy=BOX_POLICY if args.cofactors else None,
            shortlist=args.shortlist,
            seed=17,
            sampling=args.sampling,
            output=str(dest),
        )
        if any(note[k] != v for k, v in expected.items()):
            raise ValueError("Changed command or model")
        if note.get("repeats") != (protocol(args.repeats) if args.repeats else None):
            raise ValueError("Independent search settings changed")
        if note.get("coverage") != (
            coverage_protocol(args.coverage) if args.coverage else None
        ):
            raise ValueError("Coverage settings changed")
        if args.repeats:
            record["rounds"] = note["rounds"]
        ids = note["selected"]
        blocks = dest.read_text().split("$$$$\n")
        if (
            not 1 <= len(ids) <= 9
            or len(ids) != len(set(ids))
            or any(type(i) is not int or i < 0 or i >= note["poses"] for i in ids)
            or len(blocks) != len(ids) + 1
            or blocks[-1].strip()
        ):
            raise ValueError("Malformed list of poses")
        first = molecule(blocks[0] + "$$$$\n")
        record["methods"]["first"] = dict(
            sha256=sha(dest), pose=sha256(first.encode()).hexdigest(), selected=ids
        )
        record.update(candidates=note["poses"])
        record.update(strain_adjusted_ranks=note["strain_adjusted_ranks"])
        record.update(structural_atoms=note["structural_atoms"])
    (folder / (key + ".json")).write_text(
        json.dumps(record, sort_keys=True, allow_nan=False)
    )
    return (panel, key, record.get("error"))


def prepare(args, rows=None):
    args.weights = args.weights.resolve(strict=True)
    args.output = args.output.resolve()
    model = Score.load(args.weights)
    count = len(model.weights)
    if (args.steps != 1 or args.flexible) and not args.force:
        raise ValueError("Force updates require --force")
    if args.force:
        args.force = args.force.resolve(strict=True)
    force = Leeway.load(args.force) if args.force else None
    args.force_count = len(force.weights) if force else 0
    validate_grid(
        args.repeats or args.coverage,
        args.budget,
        args.sampling,
        args.spacing,
        args.flexible,
        args.steps,
    )
    args.total_count = parameter_count(
        model,
        basin=args.basin,
        force=force,
        drift=args.drift,
        shortlist=args.shortlist,
        current=args.current,
        fraction=args.fraction,
        strain_guard=args.strain_guard,
        cofactors=args.cofactors,
        repeats=args.repeats,
        coverage=args.coverage,
    )
    lanes = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [None]
    )
    if not 1 <= args.workers <= len(lanes) or args.limit < 0 or args.timeout <= 0:
        raise ValueError("Invalid CPU allocation or timeout")
    if rows is None:
        rows = problems(args.inputs.resolve(), PANELS, args.limit)
    args.output.mkdir(parents=True, exist_ok=False)
    for panel in PANELS:
        (args.output / panel / "first").mkdir(parents=True)
    study = dict(
        methods=["first"],
        seed=17,
        modes=9,
        threads=1,
        budget=args.budget,
        spacing=args.spacing,
        current=vars(CURRENTS[args.current]) if args.current else None,
        fraction=args.fraction,
        strain_guard=args.strain_guard,
        wall=vars(Wall()) if args.cofactors else None,
        box_policy=BOX_POLICY if args.cofactors else None,
        shortlist=args.shortlist,
        sampling=args.sampling,
        coefficients=count,
        forces=args.force_count,
        total_parameters=args.total_count,
        steps=args.steps,
        flexible=args.flexible,
        basin=vars(rule(args.basin)) if args.basin else None,
        drift=vars(Drift()) if args.drift else None,
        timeout=args.timeout,
        started=clock.stamp(),
        processor=clock.cpu_name(),
        platform=platform.system(),
        python=platform.python_version(),
        lanes=lanes[: args.workers],
        rows=[(p, k) for p, k, _ in rows],
        panels={k: sha(args.inputs / k / "panel.json") for k in PANELS},
        identity=identity(args.weights, args.force),
    )
    if args.repeats:
        study["repeats"] = protocol(args.repeats)
    if args.coverage:
        study["coverage"] = coverage_protocol(args.coverage)
    (args.output / "study.json").write_text(json.dumps(study, sort_keys=True))
    return rows, study


def run(args):
    rows, study = prepare(args)
    count = study["coefficients"]
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    for cpu in study["lanes"]:
        q.put(cpu)
    worker = partial(trial, args=args, coefficients=count)
    start = perf_counter()
    failures = 0
    with ProcessPoolExecutor(
        args.workers, mp_context=ctx, initializer=clock.init, initargs=(q,)
    ) as pool:
        for i, (panel, key, error) in enumerate(pool.map(worker, rows), 1):
            if error:
                failures += 1
                print(panel, key, error, flush=True)
            if i <= 4 or i % 100 == 0 or i == len(rows):
                print(
                    i, round(perf_counter() - start, 2), "errors", failures, flush=True
                )
            if i == 12 and failures > 6:
                raise RuntimeError("Most initial commands failed")
    if study["identity"] != identity(args.weights, args.force):
        raise ValueError("Engine or model changed during timing")
    (args.output / "finished").write_text(str(len(rows)))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--force", type=Path)
    p.add_argument("--budget", choices=("full", "half"), default="full")
    p.add_argument("--current", choices=tuple(CURRENTS))
    p.add_argument("--repeats", choices=REPEATS)
    p.add_argument("--coverage", choices=VARIANTS)
    p.add_argument("--fraction", type=float, choices=(0.0, 0.5, 1.0))
    p.add_argument("--spacing", type=float)
    p.add_argument("--shortlist", type=int)
    p.add_argument("--sampling", choices=SAMPLING, default="standard")
    p.add_argument("--steps", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--flexible", action="store_true")
    p.add_argument("--drift", action="store_true")
    p.add_argument("--strain-guard", action="store_true")
    p.add_argument("--cofactors", action="store_true")
    p.add_argument("--basin", nargs="?", const="equal", choices=tuple(RULES))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--timeout", type=int, default=300)
    run(p.parse_args())
