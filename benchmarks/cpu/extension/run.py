"""Run the matched six-engine CPU protocol on sealed prepared inputs."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from benchmarks.cpu.launch import METHODS, engine_command, release_module
from benchmarks.cpu.extension.pdbqt import index_map


RELEASE = "67c435870dad81fef734f174d783c0d41e127e05"
TIMEOUT = 300
INPUTS = ("protein.pdb", "query.sdf", "box.json", "site.sdf")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def environment():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT"):
        env[key] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def cpu_model():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def topology(cpu):
    root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    try:
        return ((root / "physical_package_id").read_text().strip(), (root / "core_id").read_text().strip())
    except OSError:
        return ("", str(cpu))


def choose_cpus(requested, workers):
    available = set(os.sched_getaffinity(0))
    if requested:
        chosen = []
        for item in requested.split(","):
            a, separator, b = item.partition("-")
            chosen.extend(range(int(a), int(b) + 1) if separator else [int(a)])
        if len(set(chosen)) != len(chosen) or not set(chosen) <= available or len(chosen) != workers:
            raise ValueError("Explicit CPU list must contain one distinct available CPU per lane")
        return chosen
    physical, siblings = [], []
    seen = set()
    for cpu in sorted(available):
        core = topology(cpu)
        if core in seen:
            siblings.append(cpu)
        else:
            physical.append(cpu)
            seen.add(core)
    chosen = (physical + siblings)[:workers]
    if len(chosen) != workers:
        raise ValueError("Requested more CPU lanes than available logical cores")
    return chosen


def read_roster(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(not row["target"] or Path(row["target"]).name != row["target"] for row in rows):
        raise ValueError("Invalid prepared cohort roster")
    if len({row["target"] for row in rows}) != len(rows):
        raise ValueError("Repeated target in prepared cohort roster")
    return rows


def box(source):
    center, size = json.loads((source / "box.json").read_text())
    if (len(center) != 3 or len(size) != 3 or not all(math.isfinite(float(v)) for v in center + size)
            or any(float(v) <= 0 for v in size)):
        raise ValueError("Invalid prepared pocket box")
    return center, size


def posex_receptor_pdbqt(path):
    """The original PoseX Meeko preparation and its protein-only altloc fallback."""
    from meeko import MoleculePreparation, PDBQTWriterLegacy, Polymer, ResidueChemTemplates

    def prepare(pdb):
        polymer = Polymer.from_pdb_string(pdb, chem_templates=ResidueChemTemplates.create_from_defaults(),
                                          mk_prep=MoleculePreparation(), allow_bad_res=True)
        rigid, _ = PDBQTWriterLegacy.write_from_polymer(polymer)
        if not rigid.strip():
            raise ValueError("Meeko produced an empty receptor")
        return rigid
    original = path.read_text()
    try:
        return prepare(original), "meeko"
    except Exception as error:
        print("Standard Meeko receptor preparation failed:", repr(error))
    # Exact fallback used in the original PoseX classic_prep.py: ATOM records
    # only, lexicographically first alternate identity per residue, blanked altloc.
    lines = [line for line in original.splitlines() if line.startswith("ATOM  ")]
    alternate = {}
    for line in lines:
        if line[16] != " ":
            key = line[21:27]
            alternate[key] = min(alternate.get(key, line[16]), line[16])
    fallback = "\n".join(line[:16] + " " + line[17:] for line in lines
                         if line[16] == " " or line[16] == alternate[line[21:27]]) + "\n"
    return prepare(fallback), "meeko_atom_altloc"


def prepare_pdbqt(source, destination, obabel, env, inputs, preparation="standard"):
    """Perform shared external format conversion once, outside engine timing."""
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "preparation.json"
    if receipt.is_file():
        data = json.loads(receipt.read_text())
        if data["inputs"] != inputs or data.get("preparation", "standard") != preparation:
            raise ValueError("Cached PDBQT belongs to different input geometry")
        if data["status"] == 0 and any(digest(destination / name) != sha for name, sha in data["outputs"].items()):
            raise ValueError("Cached PDBQT contents changed")
        return data
    start = time.monotonic()
    data = dict(status=0, inputs=inputs, preparation=preparation)
    try:
        from rdkit import Chem
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        molecule = Chem.MolFromMolFile(str(source / "query.sdf"))
        if molecule is None:
            raise ValueError("Invalid query SDF")
        with TemporaryDirectory(dir=destination) as directory:
            directory = Path(directory)
            with (destination / "conversion.log").open("w") as log:
                if preparation == "posex":
                    with redirect_stdout(log), redirect_stderr(log):
                        receptor, method = posex_receptor_pdbqt(source / "protein.pdb")
                    (directory / "protein.pdbqt").write_text(receptor)
                    data["receptor_preparation"] = method
                else:
                    subprocess.run([obabel, source / "protein.pdb", "-O", directory / "protein.pdbqt", "-xr", "-p", "7.4"],
                                   check=True, timeout=60, env=env, stdout=log, stderr=subprocess.STDOUT)
                    data["receptor_preparation"] = "openbabel"
            setup, = MoleculePreparation().prepare(Chem.AddHs(molecule, addCoords=True))
            text, ok, message = PDBQTWriterLegacy.write_string(setup, add_index_map=True)
            if not ok:
                raise ValueError(message)
            query = directory / "query.pdbqt"
            query.write_text(text)
            index_map(query, molecule.GetNumAtoms())
            if (directory / "protein.pdbqt").stat().st_size == 0:
                raise ValueError("Receptor preparation produced no atoms")
            data["outputs"] = {}
            for name in ("protein.pdbqt", "query.pdbqt"):
                (directory / name).replace(destination / name)
                data["outputs"][name] = digest(destination / name)
    except Exception as error:
        data.update(status=125, error=repr(error))
    data["seconds"] = time.monotonic() - start
    atomic_json(receipt, data)
    return data


def timed_command(command, cwd, env, log):
    start = time.monotonic()
    status, error = 127, None
    try:
        with log.open("w") as stream:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                status = process.wait(timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                status, error = 124, "timeout"
    except OSError as exc:
        error = repr(exc)
    return status, error, time.monotonic() - start


def predicted_path(destination, engine):
    if engine == "trim":
        return destination / "out/poses/ligand-1-poses.sdf"
    return destination / ("out.pdbqt" if engine in ("vina", "qvina2") else "out.sdf")


def case(index, row, args, module, cpu, env, hardware, manifest):
    key = row["target"]
    source = args.root / "inputs" / key
    pdbqt = args.output / "pdbqt" / key
    error = None if row["status"] == "included" else row["status"]
    inputs = manifest["inputs"][key]
    if error is None:
        try:
            for filename in INPUTS[:3]:
                if filename not in inputs:
                    raise ValueError(f"Missing {filename}")
            center, size = box(source)
        except (OSError, ValueError, TypeError) as exc:
            error = repr(exc)
    format_receipt = None
    if error is None and {"vina", "qvina2"} & set(args.methods):
        format_receipt = prepare_pdbqt(source, pdbqt, args.obabel, env,
                                       {name: inputs[name] for name in ("protein.pdb", "query.sdf")}, args.preparation)
    rotation = index % len(args.methods)
    methods = args.methods[rotation:] + args.methods[:rotation]
    for order, engine in enumerate(methods):
        destination = args.output / "runs" / key / engine
        destination.mkdir(parents=True, exist_ok=True)
        receipt = destination / "result.json"
        if receipt.is_file():
            previous = json.loads(receipt.read_text())
            if (previous["target"], previous["engine"], previous["configuration"]) != (key, engine, manifest["id"]):
                raise ValueError("Existing engine receipt belongs to a different run")
            continue
        data = dict(target=key, engine=engine, cpu=hardware["cpu_model"], cpu_model=hardware["cpu_model"], logical_cpu=cpu,
                    physical_core=topology(cpu), host=hardware["host"], shard=args.shard_index,
                    engine_order=order, configuration=manifest["id"], timeout_seconds=TIMEOUT)
        reason = error
        if reason is None and engine in ("vina", "qvina2") and format_receipt["status"]:
            reason = format_receipt.get("error", "PDBQT conversion failed")
        if reason is not None:
            data.update(status=125, seconds=None, attempted=False, stage="preparation", error=reason)
        else:
            # An interrupted call may leave partial outputs without a receipt.
            # Remove only the previous generated engine artifacts before retry.
            prior = destination / "out"
            if prior.is_dir():
                shutil.rmtree(prior)
            for name in ("out.sdf", "out.pdbqt"):
                (destination / name).unlink(missing_ok=True)
            command = engine_command(engine, module, sys.executable, args.tools, source, pdbqt,
                                     destination, center, size)
            data["command"] = list(map(str, command))
            status, failure, elapsed = timed_command(command, args.release, env, destination / "log")
            data.update(status=status, seconds=elapsed, attempted=True, stage="engine", exit_status=status)
            if status == 0:
                prediction = predicted_path(destination, engine)
                if not prediction.is_file() or prediction.stat().st_size == 0:
                    data.update(status=126, error="Engine returned success without a prediction")
                else:
                    data["prediction_sha256"] = digest(prediction)
            if failure is not None:
                data["error"] = failure
        if format_receipt is not None and engine in ("vina", "qvina2"):
            data["format_preparation_seconds"] = format_receipt["seconds"]
            data["preparation"] = args.preparation
            data["receptor_preparation"] = format_receipt.get("receptor_preparation", "openbabel" if args.preparation == "standard" else None)
        atomic_json(receipt, data)
        print(key, engine, data["status"], data["seconds"], cpu, flush=True)


def lane(cpu, cases, args, module, hardware, manifest):
    os.sched_setaffinity(0, {cpu})
    if os.sched_getaffinity(0) != {cpu}:
        raise RuntimeError("Could not isolate the CPU lane")
    env = environment()
    # The parent performs no native chemistry import before the lanes are pinned.
    os.environ.update({key: value for key, value in env.items() if key.endswith("_THREADS") or key == "OMP_THREAD_LIMIT"})
    for index, row in cases:
        case(index, row, args, module, cpu, env, hardware, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Inference-only directory with inputs/ and roster.csv")
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--obabel", default="obabel")
    parser.add_argument("--preparation", choices=("standard", "posex"), default="standard",
                        help="Use the original PoseX Meeko receptor protocol instead of the standard Open Babel conversion")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cpus", help="Comma separated logical CPU numbers/ranges, one per lane")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("The extension runner requires native Linux CPU affinity")
    if (args.workers < 1 or not 0 <= args.shard_index < args.shards
            or len(set(args.methods)) != len(args.methods)):
        parser.error("Invalid lane, shard or engine selection")
    args.root, args.tools, args.release = (path.resolve() for path in (args.root, args.tools, args.release))
    if (args.root / "answers").exists():
        parser.error("Use a separate inference-only root without the answers directory")
    args.output = (args.output or args.root).resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    roster = (args.roster or args.root / "roster.csv").resolve()
    rows = read_roster(roster)
    cpus = choose_cpus(args.cpus, args.workers)
    if (args.release / ".git").exists():
        revision = subprocess.check_output(["git", "-C", args.release, "rev-parse", "HEAD"], text=True).strip()
        if revision != RELEASE:
            raise ValueError("Trim must use the stable v0.14.0 commit")
        subprocess.run(["git", "-C", args.release, "diff", "--quiet", "HEAD", "--"], check=True)
    elif "project(docking VERSION 0.14.0 " not in (args.release / "CMakeLists.txt").read_text():
        raise ValueError("Trim source does not identify stable version 0.14.0")
    module = release_module(args.release)
    binaries = {engine: args.tools / ("gnina" if engine == "ensemble" else engine)
                for engine in args.methods if engine != "trim"}
    if "trim" in args.methods:
        for name in ("docking", "docking-pose-archive", "libdocking-rigid.so"):
            binaries[name] = args.release / "build" / name
    boot = args.tools.parent / "bootstrap.json"
    cpu = cpu_model()
    hardware = dict(cpu_model=cpu, host=platform.node(), kernel=platform.release(),
                    architecture=platform.machine(), affinity=sorted(os.sched_getaffinity(0)),
                    lanes={str(c): topology(c) for c in cpus})
    inputs = {}
    for row in rows:
        key = row["target"]
        source = args.root / "inputs" / key
        inputs[key] = {name: digest(source / name) for name in INPUTS if (source / name).is_file()}
    config = dict(roster_sha256=digest(roster), methods=args.methods, timeout=TIMEOUT,
                  seed=17, threads=1, release_commit=RELEASE, bootstrap_sha256=digest(boot) if boot.is_file() else None,
                  binaries={name: digest(path) for name, path in binaries.items()}, inputs=inputs,
                  shards=args.shards, shard_index=args.shard_index, hardware=hardware)
    # Keep historical standard manifests resume-compatible. A PoseX run
    # has an explicit separate configuration and cannot reuse Open Babel outputs.
    if args.preparation == "posex":
        config["preparation"] = "posex"
    manifest = dict(config, id=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest())
    # Normalize tuple-valued CPU topology for reliable JSON resume equality.
    manifest = json.loads(json.dumps(manifest))
    path = args.output / "manifest.json"
    if path.is_file() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing extension results belong to different inputs, binaries, or CPU lanes")
    atomic_json(path, manifest)
    selected = [(i, row) for i, row in enumerate(rows) if i % args.shards == args.shard_index]
    if not selected:
        raise ValueError("No cases in selected shard")
    workers = [mp.Process(target=lane, args=(cpu, selected[i::len(cpus)], args, module, hardware, manifest))
               for i, cpu in enumerate(cpus)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    if any(worker.exitcode != 0 for worker in workers):
        raise SystemExit("A CPU lane failed; rerun to resume missing engine receipts")
    expected = len(selected) * len(args.methods)
    complete = sum((args.output / "runs" / row["target"] / engine / "result.json").is_file()
                   for _, row in selected for engine in args.methods)
    if complete != expected:
        raise SystemExit(f"Incomplete extension shard: {complete}/{expected} engine receipts")
    print("finished", complete, "engine receipts", cpu, flush=True)
    (args.output / "finished").touch()


if __name__ == "__main__":
    main()
