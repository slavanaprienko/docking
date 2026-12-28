"""After sealing Chaplet, compare best unranked distances at matched effort.

Each field reports a pooled count of training cases. The same initial pool is
available under each budget. Rank-one and physical status are separate tests.
"""

from pathlib import Path
import argparse
import numpy as np
from research.tributary.kit import Training, digest, write, sha
from research.tributary.physical import read_records
from research.rapids import delta, channel


def evaluate(job):
    from rdkit import Chem
    from research.tributary.physical import setup

    kit, folder, row = job
    t, _ = setup(kit)
    i = row["id"]
    path = folder / (i + ".npz")
    if path.is_symlink() or sha(path) != row["pool"]:
        raise ValueError("Changed ring ensemble")
    mol, _ = t.targets.molecule(t.data.read(i, "query.sdf"))
    truth = Chem.MolFromMolBlock(
        t.data.read(i, "truth.sdf").decode(), sanitize=False, removeHs=False
    )
    result = {}
    with np.load(path, allow_pickle=False) as buf:
        for arm in ("initial", "reseed", "alternate"):
            r = channel.measured(truth, mol, buf[arm])
            result[arm] = dict(n=len(r), distance=min(r) if r else None)
    return dict(id=i, distances=result)


def run(kit, root, out, workers):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    with Training(kit) as t:
        folder = root / "chaplet"
        m, rows = delta.records(t, folder)
        cache = read_records(folder / "starts")
        tags = {r["id"]: r for r in cache}
        if m["shapes"] != digest(cache) or len(tags) != len(cache):
            raise ValueError("Unmatched inputs")
        selected = []
        for row in rows:
            q = tags[t.data.rows[row["id"]]["files"]["query.sdf"]]
            if ("pool" in row) != (q["selected"] >= 0) or row["extra"] != max(
                0, q["selected"]
            ):
                raise ValueError("Unmatched ensemble")
            if "pool" in row:
                selected.append((t.path, folder / "starts", row))
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(evaluate, selected))
        report = {}
        for label in ("cross", "redock"):
            cases = [r for r in results if t.data.rows[r["id"]]["task"] == label]
            n = len(cases)
            groups = len({t.data.rows[r["id"]]["group"] for r in cases})
            inputs = len({t.data.rows[r["id"]]["files"]["query.sdf"] for r in cases})
            metrics = {}
            for name in ("initial", "reseed", "alternate"):
                d = [
                    min(
                        v["distance"]
                        for k, v in q["distances"].items()
                        if k in ("initial", name) and v["distance"] is not None
                    )
                    for q in cases
                ]
                metrics[name] = dict(
                    one=sum(x <= 1.0 for x in d),
                    two=sum(x <= 2.0 for x in d),
                    median=float(np.median(d)),
                )
            report[label] = dict(cases=n, groups=groups, inputs=inputs, metrics=metrics)
            print(label, report[label], flush=True)
        write(out.with_suffix(".private.json"), results)
        write(
            out,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                judge=sha(channel.__file__),
                input=digest(m),
                distances=digest(results),
                report=report,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
