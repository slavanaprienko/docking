"""Development diagnostic only. Check training selections with the locked pose evaluator.

Requires the pinned Linux scoring environment and scoring modules from Headwaters.
Inputs are strictly tied to the released training archive. Validation is scored
by a separate judge using the official Headwaters commands.
"""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np

from docking.tributary.output import as_sdf
from .kit import Training, digest, load, sha, write


def read_records(path):
    return [json.loads(r) for r in (path / "jobs.jsonl").read_text().splitlines()]


@lru_cache(maxsize=1)
def setup(path):
    from docking_benchmarks.poses import make_evaluator

    return Training(path), make_evaluator()


def score(job):
    from docking_benchmarks.poses import score_pose

    kit, pool, entry, choices = job
    tr, judge = setup(kit)
    i = entry["id"]
    source = pool / (i + ".npz")
    if sha(source) != entry["sha256"]:
        raise ValueError("Corrupt pool")
    with np.load(source, allow_pickle=False) as a:
        coords = a["xyz"]
    out = {}
    with TemporaryDirectory() as folder:
        root = tr.data.extract(i, Path(folder) / "case", labels=True)
        mol, _ = tr.targets.molecule((root / "query.sdf").read_bytes())
        pred = root / "output.sdf"
        for n in sorted(set(choices.values())):
            if not 0 <= n < len(coords):
                raise ValueError("Invalid selection index")
            pred.write_text(as_sdf(mol, coords[n]))
            try:
                result = score_pose(judge, root, pred, root / "truth.sdf")
                out[n] = dict(
                    index=n,
                    rmsd=result["rmsd"],
                    geometry=result["geometry"],
                    hit=result["joint"],
                    failed=[k for k, v in result["flags"].items() if not v],
                )
            except (
                RuntimeError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                AssertionError,
                StopIteration,
                OverflowError,
            ) as exc:
                out[n] = dict(
                    index=n,
                    rmsd=None,
                    geometry=False,
                    hit=False,
                    failed=[type(exc).__name__],
                )
    return dict(id=i, evaluations={name: out[k] for name, k in choices.items()})


def summarize(data, rows, method, task):
    groups = {}
    n = hits = close = valid = one = 0
    failures = Counter()
    for r in rows:
        meta = data.data.rows[r["id"]]
        if meta["task"] != task:
            continue
        group = meta["group"]
        evaluation = r["evaluations"][method]
        groups.setdefault(group, []).append(evaluation["hit"])
        n += 1
        close += evaluation["geometry"]
        valid += not evaluation["failed"]
        hits += evaluation["hit"]
        one += evaluation["hit"] and evaluation["rmsd"] <= 1
        if evaluation["geometry"]:
            failures.update(evaluation["failed"])
    return dict(
        cases=n,
        hits=hits,
        case=hits / n,
        groups=len(groups),
        valid=valid,
        geometry=close,
        within_1=one,
        group=float(np.mean([np.mean(v) for v in groups.values()])),
        failures=dict(failures),
    )


def main(kit, samples, selection, output, methods, workers):
    from concurrent.futures import ProcessPoolExecutor
    from time import monotonic
    import multiprocessing

    with Training(kit) as data:
        pool = load(samples / "manifest.json")
        entries = read_records(samples)
        choices = load(selection / "selection.json")
        meta = load(selection / "manifest.json")
        if (
            meta["pool"] != digest(pool)
            or digest(choices) != meta["selection"]
            or pool["data"] != data.provenance()
            or digest(entries) != pool["jobs_sha256"]
            or [e["id"] for e in entries] != data.ids
            or any(set(choices[m]) != set(data.ids) for m in methods)
        ):
            raise ValueError("Expected a complete selection on this training pool")
        output.mkdir(parents=True, exist_ok=False)
        jobs = [
            (kit, samples, e, {m: choices[m][e["id"]] for m in methods})
            for e in entries
        ]
        t = monotonic()
        results = []
        with (
            ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("spawn")
            ) as ex,
            (output / "jobs.jsonl").open("x") as f,
        ):
            for result in ex.map(score, jobs, chunksize=2):
                f.write(json.dumps(result, allow_nan=False, sort_keys=True) + "\n")
                results.append(result)
                if len(results) % 100 == 0:
                    f.flush()
                    print(
                        f"{len(results)}/{len(jobs)} in {monotonic() - t:.1f} s",
                        flush=True,
                    )
        metrics = {
            m: {a: summarize(data, results, m, a) for a in ("cross", "redock")}
            for m in methods
        }
        write(
            output / "manifest.json",
            dict(
                pool=digest(pool),
                selection=digest(choices),
                jobs_sha256=digest(results),
                source=sha(__file__),
                metrics=metrics,
            ),
        )
        print(metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "selection", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("methods", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    main(**vars(p.parse_args()))
