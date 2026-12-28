"""Attach protein-site assignments to authenticated nested Optic lists."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import scipy
from rdkit import rdBase

from docking.tributary import chemistry
from docking.keystone import sites
from research.tributary.kit import Training, digest, write, sha
from research.tributary.sample import read_case
from .. import braid
from . import contacts


def module(study):
    if study == "rivet":
        return contacts
    if study == "dewpoint":
        from . import water

        return water
    raise ValueError("Unregistered contact experiment")


@lru_cache(maxsize=1)
def inputs(kit):
    return Training(kit)


def row(job):
    kit, folder, r, study = job
    t = inputs(kit)
    example = chemistry.prepare(*t.inputs(r["id"]))
    block = read_case(folder, r)
    start = monotonic()
    values = module(study).measure(example, block["xyz"])
    elapsed = monotonic() - start
    if values.shape != (r["poses"], 32) or not np.isfinite(values).all():
        raise ValueError("Incomplete measurements")
    return r["id"], values.astype(np.float32), elapsed


def program(study):
    return {
        "source": sha(__file__),
        "plan": sha(
            Path(__file__).with_name("PLAN.md" if study == "rivet" else "WATER.md")
        ),
        "study": sha(module(study).__file__),
        "contacts": sha(contacts.__file__),
        "chemistry": sha(chemistry.__file__),
        "ligand": sha(sites.__file__),
    }


def run(kit, root, out, workers, study):
    if (np.__version__, scipy.__version__, rdBase.rdkitVersion) != (
        "1.26.4",
        "1.13.1",
        "2024.09.6",
    ):
        raise ValueError("Use the training dependency versions")
    start = monotonic()
    with Training(kit) as t:
        t.data.verify()
        folder, meta, rows, *_ = braid.read(t, root)
        if len(rows) != 4469 or not 1 <= workers <= 16:
            raise ValueError("Wrong roster or worker count")
        out.mkdir(exist_ok=False, parents=True)
        src = program(study)
        jobs = [(kit, folder, r, study) for r in rows]
        x, times = [], []
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for j, (key, values, duration) in enumerate(
                pool.map(row, jobs, chunksize=8), 1
            ):
                if key != t.ids[j - 1]:
                    raise ValueError("Different roster")
                x.append(values)
                times.append(duration)
                if j % 400 == 0:
                    print(j, "cases", round(monotonic() - start, 2), "s", flush=True)
        if program(study) != src:
            raise ValueError("Study code changed during measurement")
        matrix = np.concatenate(x)
        dest = out / "chemistry.npy"
        np.save(dest, matrix, allow_pickle=False)
        proof = dict(
            inputs=t.provenance(),
            source=src,
            study=study,
            columns=list(module(study).NAMES),
            upstream=digest(meta),
            order=meta["jobs_sha256"],
            shape=list(matrix.shape),
            matrix=sha(dest),
            poses=int(len(matrix)),
            cases=len(times),
            seconds=dict(
                mean=float(np.mean(times)),
                median=float(np.median(times)),
                wall=monotonic() - start,
                workers=workers,
            ),
            environment=dict(
                rdkit=rdBase.rdkitVersion,
                numpy=np.__version__,
                scipy=scipy.__version__,
                machine=platform.machine(),
            ),
        )
        write(out / "measure.json", proof)
        print(proof["cases"], proof["poses"], proof["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--study", choices=("rivet", "dewpoint"), required=True)
    run(**vars(p.parse_args()))
