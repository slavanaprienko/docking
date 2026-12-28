"""Create physical measurements for the fixed nested pose library."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from time import monotonic
from pathlib import Path
import numpy as np

from docking.tributary import chemistry
from docking.keystone import sites
from research.tributary.kit import Training, sha, write
from research.tributary.sample import packet, read_case
from . import vault


def descriptor(method):
    if method == "lagoon":
        from docking.keystone import lagoon

        return lagoon
    if method == "polar":
        return sites
    if method == "skin":
        from docking.keystone import skin

        return skin
    raise ValueError(method)


def one(job):
    kit, folder, row, method = job
    system = chemistry.prepare(*packet(kit).inputs(row["id"]))
    poses = read_case(folder, row)["xyz"]
    columns, m = descriptor(method).measure(system, poses)
    if (
        m.shape != (row["poses"], len(columns))
        or len(columns) != len(set(columns))
        or not np.isfinite(m).all()
    ):
        raise ValueError("Measurements do not correspond to input")
    return columns, m


def run(kit, root, method, out, workers):
    with Training(kit) as t:
        _, rows, _ = vault.roster(t, root)
        out.mkdir(exist_ok=False, parents=True)
        start = monotonic()
        jobs = [(kit, root / "jasper", row, method) for row in rows]
        names = None
        values = []
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            for i, (n, x) in enumerate(executor.map(one, jobs, chunksize=3), 1):
                if names is None:
                    names = n
                if names != n:
                    raise ValueError("Changed measurements")
                values.append(x)
                if i % 500 == 0:
                    print(i, len(jobs), round(monotonic() - start, 2), flush=True)
        mat = np.concatenate(values)
        file = out / "values.npy"
        np.save(file, mat, allow_pickle=False)
        module = descriptor(method)
        native = Path(module.__file__).parent
        write(
            out / "manifest.json",
            dict(
                poses=vault.POSES,
                data=t.provenance(),
                names=names,
                sha256=sha(file),
                source=sha(__file__),
                terms=sha(module.__file__),
                native={f.name: sha(f) for f in sorted(native.glob("*.cpp"))},
                method=method,
            ),
        )
        print(method, mat.shape, round(monotonic() - start, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["kit", "root", "out"]:
        p.add_argument(key, type=Path)
    p.add_argument("--method", default="polar")
    p.add_argument("--workers", type=int, default=12)
    run(**vars(p.parse_args()))
