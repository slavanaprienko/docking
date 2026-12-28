"""Generate training poses without labels. A separate pass assigns RMSD targets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import monotonic
import json
import multiprocessing
import platform

import numpy as np
from rdkit import rdBase

from docking.tributary import _rill, chemistry
from docking.tributary.sampling import budget
from .kit import Training, digest, load, sha, write


def search_sources():
    here = Path(chemistry.__file__).parent
    return {
        p.relative_to(here).as_posix(): sha(p)
        for p in [here / "chemistry.py", *sorted((here / "native").glob("*.*"))]
        if p.suffix in (".py", ".hpp", ".cpp")
    }


def search_identity():
    sources = search_sources()
    # Binding and contact analysis are recorded separately. The sampler in
    # the native headers and chemical perception must match at cache reuse.
    return {
        k: v
        for k, v in sources.items()
        if k not in ("native/module.cpp", "native/contacts.hpp")
    }


def machine():
    return dict(
        platform=platform.platform(),
        python=platform.python_version(),
        machine=platform.machine(),
        rdkit=rdBase.rdkitVersion,
        numpy=np.__version__,
        native_sha256=sha(_rill.__file__),
        source=search_sources(),
    )


def numeric_save(path, **arrays):
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as raw:
        np.savez(raw, **arrays)
    tmp.rename(path)
    return sha(path)


@lru_cache(maxsize=1)
def packet(kit):
    return Training(kit)


def generate(job):
    kit, destination, settings, case = job
    data = packet(kit)
    t = monotonic()
    system = chemistry.prepare(*data.inputs(case))
    pocket = system.native()
    built = monotonic()
    pool = pocket.search(**budget(settings, len(system.hinges)))
    end = monotonic()
    if len(pool["xyz"]) < 1 or not all(np.isfinite(a).all() for a in pool.values()):
        raise ValueError(f"Bad pose generation for {case}")
    fp = numeric_save(destination / (case + ".npz"), **pool)
    return dict(
        id=case,
        sha256=fp,
        poses=len(pool["xyz"]),
        starts=pool["attempts"],
        atoms=len(system.ligand),
        bonds=len(system.hinges),
        symmetry=len(system.symmetry),
        prepare_seconds=round(built - t, 6),
        search_seconds=round(end - built, 6),
    )


def run_jobs(jobs, worker, destination, workers):
    if workers < 1:
        raise ValueError("Use at least one worker")
    start = monotonic()
    rows = []
    with (
        (destination / "jobs.jsonl").open("x") as stream,
        ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
    ):
        for row in pool.map(worker, jobs, chunksize=4):
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 100 == 0:
                stream.flush()
                print(
                    f"{len(rows)}/{len(jobs)} in {monotonic() - start:.1f} s",
                    flush=True,
                )
    print(f"{len(rows)} cases in {monotonic() - start:.1f} s", flush=True)
    return rows


def read_jobs(path):
    return [json.loads(line) for line in (path / "jobs.jsonl").read_text().splitlines()]


def validate_store(folder, data, *, full=True):
    meta = load(folder / "manifest.json")
    jobs = read_jobs(folder)
    ids = [r["id"] for r in jobs]
    if (
        meta["data"] != data.provenance()
        or digest(jobs) != meta["jobs_sha256"]
        or meta["search_identity"] != search_identity()
        or meta["machine"]["rdkit"] != rdBase.rdkitVersion
        or ids != data.ids[: len(ids)]
        or len(ids) == 0
        or (full and ids != data.ids)
    ):
        raise ValueError(
            "Expected a complete, consistent training pool with identical search code"
        )
    if meta["settings"].get("schedule") and meta.get("budget_sha256") != sha(
        Path(chemistry.__file__).with_name("sampling.py")
    ):
        raise ValueError("Search schedule code changed")
    for r in jobs:
        b = budget(meta["settings"], r["bonds"])
        if r["starts"] != b["breadth"] * (2 + b["rounds"]) or r["poses"] > b["limit"]:
            raise ValueError("Search effort inconsistent with settings")
    return meta, jobs


def read_case(folder, job):
    p = folder / (job["id"] + ".npz")
    if p.is_symlink() or sha(p) != job["sha256"]:
        raise ValueError(f"Changed data for {job['id']}")
    with np.load(p, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def main(args):
    settings = dict(
        seed=args.seed,
        breadth=args.breadth,
        rounds=args.rounds,
        limit=args.limit,
        spacing=args.spacing,
    )
    if args.schedule != "constant":
        settings["schedule"] = args.schedule
    with Training(args.kit) as data:
        data.data.verify()
        if args.first and not 0 < args.first <= len(data.ids):
            raise ValueError("Invalid sample length")
        ids = data.ids[: args.first]
        destination = args.output
        destination.mkdir(parents=True, exist_ok=False)
        meta = dict(
            data=data.provenance(),
            machine=machine(),
            search_identity=search_identity(),
            settings=settings,
            workers=args.workers,
            command_sha256=sha(__file__),
            budget_sha256=sha(Path(chemistry.__file__).with_name("sampling.py")),
            cases=len(ids),
            fitted=False,
        )
        jobs = [(args.kit, destination, settings, i) for i in ids]
        rows = run_jobs(jobs, generate, destination, args.workers)
        if [r["id"] for r in rows] != ids:
            raise ValueError("Incomplete candidate roster")
        write(destination / "manifest.json", dict(meta, jobs_sha256=digest(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--first",
        type=int,
        help="Training smoke run only. Partial pools cannot be fit.",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--breadth", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--spacing", type=float, default=0.58)
    parser.add_argument(
        "--schedule", choices=("constant", "adaptive"), default="constant"
    )
    main(parser.parse_args())
