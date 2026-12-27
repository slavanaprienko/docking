"""Time the public Leyden command on frozen inputs before evaluating any poses.

Every case starts a fresh Python interpreter and includes receptor preparation.
Only the receptor, query and numerical box enter the command. Preserve each
SDF and its independent first-record checksum for verification.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

from benchmarks.box import clock
from benchmarks.box.arena import problems
from benchmarks.pareto.run import THREAD_VARS, molecule
from benchmarks.pareto.stage import PANELS, sha
from benchmarks.plumbline.clock import launch
from docking.plumbline.leyden import AMBER, BINARY, ROOT
from . import leyden


def identity():
    packages = (ROOT / "docking", ROOT / "benchmarks")
    files = [
        BINARY,
        AMBER,
        ROOT / "build/reduce",
        ROOT / "bin/docking",
        ROOT / "benchmarks/requirements-cpu.txt",
        leyden.HERE / "evidence/models.json",
        leyden.HERE / "evidence/validation.json",
        *leyden.WEIGHTS.glob("*.json"),
        *(p for package in packages for p in package.rglob("*.py")),
        *(BINARY.parent).glob("libdocking-rigid.*"),
    ]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def trial(row, *, output, timeout, calibration):
    panel, key, source = row
    folder = output / panel
    dest = folder / "first" / (key + ".sdf")
    center, size = json.loads((source / "box.json").read_bytes())
    cmd = [
        sys.executable,
        str(ROOT / "bin/docking"),
        "plumbline",
        "leyden",
        "--receptor",
        str(source / "protein.pdb"),
        "--ligand",
        str(source / "query.sdf"),
        "--center",
        *map(str, center),
        "--size",
        *map(str, size),
        "--modes",
        "9",
        "--out",
        str(dest),
    ]
    env = dict(os.environ)
    for name in ("PYTHONPATH", "DOCKING_REDUCE"):
        env.pop(name, None)
    env.update({name: "1" for name in THREAD_VARS})
    env.update(PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    started = clock.stamp()
    record, stdout = launch(cmd, env, timeout)
    record.update(panel=panel, case=key, cpu=clock.CPU, started=started, methods={})
    if "error" not in record:
        note = json.loads(stdout)
        expected = dict(
            profile="leyden",
            calibration=calibration,
            search=leyden.SEARCH,
            center=center,
            size=size,
            cached=False,
            chain=None,
            output=str(dest),
            parameters=521,
            nomination_coefficients=410,
            total_parameters=931,
            fitted_parameters=911,
            receptor=sha(source / "protein.pdb"),
        )
        if any(note[k] != v for k, v in expected.items()):
            raise ValueError("Changed Leyden request or model")
        ids = note["selected"]
        blocks = dest.read_bytes().split(b"$$$$\n")
        if (
            not 1 <= len(ids) <= 9
            or len(ids) != len(set(ids))
            or note["poses"] != len(ids)
            or any(type(i) is not int or not 0 <= i < note["candidates"] for i in ids)
            or len(blocks) != len(ids) + 1
            or blocks[-1]
            or any(
                f">  <rank>\n{i}\n\n".encode() not in block
                for i, block in enumerate(blocks[:-1], 1)
            )
        ):
            raise ValueError("Malformed ordered poses")
        first = blocks[0] + b"$$$$\n"
        record["methods"]["first"] = dict(
            sha256=sha(dest),
            first_sha256=sha256(first).hexdigest(),
            pose=sha256(molecule(first.decode()).encode()).hexdigest(),
            selected=ids,
        )
        for field in (
            "candidates",
            "nominees",
            "ligand_charge_fallback",
            "strain_adjusted_ranks",
            "polar_h",
        ):
            record[field] = note[field]
    (folder / (key + ".json")).write_text(
        json.dumps(record, sort_keys=True, allow_nan=False)
    )
    return panel, key, record.get("error")


def run(args):
    lanes = (
        sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [None]
    )
    if not 1 <= args.workers <= len(lanes) or args.limit < 0 or args.timeout <= 0:
        raise ValueError("Invalid CPU allocation or timeout")
    files = identity()
    _, _, calibration, _ = leyden.equation()
    rows = problems(args.inputs.resolve(), PANELS, args.limit)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for panel in PANELS:
        (output / panel / "first").mkdir(parents=True)
    study = dict(
        files=files,
        calibration=calibration,
        modes=9,
        methods=["first"],
        threads=1,
        cases=len(rows),
        rows=[(panel, key) for panel, key, _ in rows],
        processor=clock.cpu_name(),
        workers=args.workers,
        timeout=args.timeout,
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        started=clock.stamp(),
        panels={k: sha(args.inputs / k / "panel.json") for k in PANELS},
    )
    (output / "study.json").write_text(
        json.dumps(study, sort_keys=True, indent=2) + "\n"
    )
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    for cpu in lanes[: args.workers]:
        queue.put(cpu)
    worker = partial(
        trial, output=output, timeout=args.timeout, calibration=calibration
    )
    start = perf_counter()
    failures = 0
    with ProcessPoolExecutor(
        args.workers, mp_context=ctx, initializer=clock.init, initargs=(queue,)
    ) as pool:
        for n, (panel, key, error) in enumerate(pool.map(worker, rows), 1):
            if error:
                failures += 1
                print(panel, key, error, flush=True)
            if n <= 4 or n % 100 == 0 or n == len(rows):
                print(
                    n,
                    "cases",
                    failures,
                    "failures",
                    round(perf_counter() - start, 2),
                    "s",
                    flush=True,
                )
    if files != identity():
        raise ValueError("Packaged code or weights changed during timing")
    (output / "finished").write_text(str(len(rows)))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--limit", type=int, default=0, help="Optional sample size per panel"
    )
    p.add_argument("--timeout", type=int, default=300)
    run(p.parse_args())
