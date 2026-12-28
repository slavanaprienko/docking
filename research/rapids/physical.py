"""Apply all registered checks to folded training predictions, preserving failures."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic
from tempfile import TemporaryDirectory

import numpy as np

from docking.tributary.output import as_sdf
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.physical import read_records, setup, summarize


def judge_batch(job):
    from docking_benchmarks.poses import score_pose

    kit, root, rows, selected = job
    tr, assessor = setup(kit)
    results = []
    for row in rows:
        i = row["id"]
        poses = root / (i + ".npz")
        if poses.is_symlink() or sha(poses) != row["sha256"]:
            raise ValueError("Changed folded prediction")
        with np.load(poses, allow_pickle=False) as f:
            xyz = f["xyz"]
        if len(xyz) != row["poses"] or not np.isfinite(xyz).all():
            raise ValueError("Incomplete prediction")
        with TemporaryDirectory() as temp:
            directory = tr.data.extract(i, Path(temp) / "case", labels=True)
            mol, _ = tr.targets.molecule((directory / "query.sdf").read_bytes())
            pred = directory / "pose.sdf"
            values = {}
            cache = {}
            for name, idx in selected:
                sdf = as_sdf(mol, xyz[idx])
                if sdf not in cache:
                    pred.write_text(sdf)
                    try:
                        r = score_pose(
                            assessor, directory, pred, directory / "truth.sdf"
                        )
                        cache[sdf] = dict(
                            hit=r["joint"],
                            geometry=r["geometry"],
                            rmsd=r["rmsd"],
                            failed=[k for k, v in r["flags"].items() if not v],
                        )
                    except (
                        OSError,
                        ValueError,
                        RuntimeError,
                        IndexError,
                        KeyError,
                        AssertionError,
                        TypeError,
                        OverflowError,
                        StopIteration,
                    ) as exc:
                        cache[sdf] = dict(
                            hit=False,
                            geometry=False,
                            rmsd=None,
                            failed=[type(exc).__name__],
                        )
                values[name] = cache[sdf]
            results.append(dict(id=i, evaluations=values))
    return results


def run(kit, root, out, methods, workers):
    with Training(kit) as t:
        meta = load(root / "manifest.json")
        rows = read_records(root)
        if (
            meta["data"] != t.provenance()
            or meta["jobs_sha256"] != digest(rows)
            or [r["id"] for r in rows] != t.ids
            or len(set(methods)) != len(methods)
            or len(meta["names"]) != len(set(meta["names"]))
        ):
            raise ValueError("Missing or changed training predictions")
        selected = [(x, meta["names"].index(x)) for x in methods]
        checks = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
        by_query = defaultdict(list)
        for r in rows:
            i = r["id"]
            if r["fold"] != checks[i] or r["poses"] != len(meta["names"]):
                raise ValueError("Wrong check fold or incomplete selection")
            by_query[t.data.rows[i]["files"]["query.sdf"]].append(r)
        out.mkdir(exist_ok=False)
        jobs = [(kit, root, group, selected) for group in by_query.values()]
        start = monotonic()
        scored = {}
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for k, result in enumerate(pool.map(judge_batch, jobs), 1):
                scored.update((r["id"], r) for r in result)
                if k % 20 == 0:
                    print(
                        f"{k}/{len(jobs)} inputs, {len(scored)} cases in {monotonic() - start:.1f}s",
                        flush=True,
                    )
        ordered = [scored[i] for i in t.ids]
        summary = {
            m: {task: summarize(t, ordered, m, task) for task in ("cross", "redock")}
            for m in methods
        }
        write(out / "scores.json", ordered)
        write(
            out / "manifest.json",
            dict(
                input=digest(meta),
                data=t.provenance(),
                scores=digest(ordered),
                source=sha(__file__),
                metrics=summary,
            ),
        )
        for m in methods:
            print(m, summary[m], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("kit", "root", "out"):
        p.add_argument(x, type=Path)
    p.add_argument("methods", nargs="+")
    p.add_argument("--workers", type=int, default=8)
    run(**vars(p.parse_args()))
