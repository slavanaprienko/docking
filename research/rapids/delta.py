"""Recheck changed training poses only after verifying exact coordinate equality.

Original results must have been produced with physical.py. Copy a result
only within its own case, and only when every coordinate is unchanged.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, digest, sha, load, write
from . import physical


def require(ok):
    if not ok:
        raise ValueError("Different roster, evaluator, or coordinates")


def records(t, root):
    meta = load(root / "manifest.json")
    rows = physical.read_records(root)
    require(
        t.ids == [r["id"] for r in rows]
        and meta["jobs_sha256"] == digest(rows)
        and meta["data"] == t.provenance()
    )
    return meta, rows


def read(root, row):
    p = root / (row["id"] + ".npz")
    require(not p.is_symlink() and sha(p) == row["sha256"])
    with np.load(p, allow_pickle=False) as arrays:
        a = arrays["xyz"]
    require(len(a) == row["poses"] and np.isfinite(a).all())
    return a


def run(kit, src, prior, folder, out, workers):
    with Training(kit) as t:
        parent, original = records(t, src)
        meta, current = records(t, folder)
        prior_header = load(prior / "manifest.json")
        scores = load(prior / "scores.json")
        require(
            prior_header["data"] == t.provenance()
            and prior_header["input"] == meta["parent"] == digest(parent)
            and prior_header["source"] == sha(physical.__file__)
            and prior_header["scores"] == digest(scores)
            and meta["names"] == ["wick"]
        )
        method = meta["method"]
        index = parent["names"].index(method)
        folds = {i: k for k, (_, ids) in enumerate(t.folds, 1) for i in ids}
        selected = [("wick", 0)]
        retained = {}
        batches = defaultdict(list)
        for r, p, v in zip(current, original, scores, strict=True):
            key = r["id"]
            require(
                p["id"] == v["id"] == key
                and folds[key] == r["fold"] == p["fold"]
                and r["poses"] == 1
                and method in v["evaluations"]
            )
            if np.array_equal(read(folder, r)[0], read(src, p)[index]):
                require(not r["changed"])
                retained[key] = dict(
                    id=key, evaluations={"wick": v["evaluations"][method]}
                )
            else:
                require(r["changed"])
                batches[t.data.rows[key]["files"]["query.sdf"]].append(r)
        reused = len(retained)
        print(
            f"Reusing {reused} exact coordinate matches. Checking {len(t.ids) - reused} changes.",
            flush=True,
        )
        out.mkdir(exist_ok=False)
        jobs = [(kit, folder, rows, selected) for rows in batches.values()]
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for values in pool.map(physical.judge_batch, jobs):
                retained.update((row["id"], row) for row in values)
        ordered = [retained[i] for i in t.ids]
        metrics = {
            task: physical.summarize(t, ordered, "wick", task)
            for task in ("cross", "redock")
        }
        changes = {}
        for task in metrics:
            pairs = zip(ordered, scores, strict=True)
            diffs = [
                int(a["evaluations"]["wick"]["hit"])
                - int(b["evaluations"][method]["hit"])
                for a, b in pairs
                if t.data.rows[a["id"]]["task"] == task
            ]
            changes[task] = dict(gained=diffs.count(1), lost=diffs.count(-1))
            print(task, changes[task], metrics[task], flush=True)
        write(out / "scores.json", ordered)
        write(
            out / "manifest.json",
            dict(
                input=digest(meta),
                data=t.provenance(),
                scores=digest(ordered),
                source=sha(__file__),
                parent=digest(prior_header),
                judge=sha(physical.__file__),
                metrics={"wick": metrics},
                reused=reused,
                changes=changes,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "src", "prior", "folder", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
