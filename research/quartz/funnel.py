"""Use training labels to bound the poses available at different shortlist sizes.

No prediction program reads these results. For each prefix the lower bound counts
an actual, physically verified pose, retaining any successful shorter prefix.
The geometric count gives an upper bound before further refinement.
"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import multiprocessing
import numpy as np

from research.rapids.physical import judge_batch
from research.tributary.kit import Training, digest, load, sha, write

RANKS = ("1", "3", "9", "24", "48", "all")
MODES = ("mode1", "mode3", "mode9")
NAMES = RANKS + MODES


def closest(order, y, n):
    prefix = order[:n]
    return int(prefix[np.argmin(y[prefix])])


def distinct(support, distance2, cutoff=2.25, limit=9):
    """Consider the strongest supported placement of each distinct orientation."""
    kept = []
    for k in np.argsort(-support, kind="stable"):
        if not kept or np.all(distance2[k, kept] >= cutoff**2):
            kept.append(int(k))
            if len(kept) == limit:
                break
    return np.asarray(kept)


def choose(job):
    from docking.rapids.ford import Modes
    from research.tributary.sample import numeric_save
    from . import pools

    case, y, out = job
    sys, coords, x = pools.inputs(case)
    if len(coords) != len(y) or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError("Missing training distances")
    score = x @ case.rank
    ordered = np.argsort(-score, kind="stable")
    modes = Modes.select(sys, coords, score)
    if not np.array_equal(ordered[:48], modes.indices):
        raise ValueError("Wrong Jade shortlist")
    support = modes.expected(1.05, 2.5)
    selected = modes.indices[distinct(support, modes.d2)]
    best = [closest(ordered, y, len(y) if k == "all" else int(k)) for k in RANKS]
    best += [closest(selected, y, int(k[4:])) for k in MODES]
    path = out / (case.key + ".npz")
    fp = numeric_save(path, xyz=coords[best])
    return dict(
        id=case.key,
        fold=case.fold,
        sha256=fp,
        poses=len(best),
        distance=y[best].tolist(),
        representatives=len(selected),
        candidates=len(coords),
        score_rank=int(np.where(ordered == selected[0])[0][0]) + 1,
    )


def select(kit, base, out, workers):
    from . import pools
    from research.tributary.sample import run_jobs

    with Training(kit) as t:
        requests, meta = pools.roster(t, base)
        y, proof = pools.targets(t, base)
        out.mkdir(parents=True, exist_ok=False)
        jobs = [(r, y[r.key], out) for r in requests]
        rows = run_jobs(jobs, choose, out, workers)
        write(
            out / "diagnostic.json",
            dict(
                role="training_label_oracle",
                data=t.provenance(),
                inputs=meta,
                proof=proof,
                names=NAMES,
                source=sha(__file__),
                rows=rows,
                rows_sha256=digest(rows),
            ),
        )
        for task in ("cross", "redock"):
            d = np.array(
                [r["distance"] for r in rows if t.data.rows[r["id"]]["task"] == task]
            )
            print(task, "geometry", dict(zip(NAMES, (d <= 2).sum(0).tolist())))


def prefix_hits(values):
    hit = np.asarray(values, dtype=bool)
    return np.concatenate(
        [
            np.logical_or.accumulate(hit[: len(RANKS)]),
            np.logical_or.accumulate(hit[len(RANKS) :]),
        ]
    )


def assess(kit, base, out, workers):
    with Training(kit) as t:
        meta = load(base / "diagnostic.json")
        rows = meta["rows"]
        folds = {i: f for f, (_, ids) in enumerate(t.folds, 1) for i in ids}
        if (
            meta["role"] != "training_label_oracle"
            or meta["data"] != t.provenance()
            or meta["source"] != sha(__file__)
            or meta["names"] != list(NAMES)
            or meta["rows_sha256"] != digest(rows)
            or [(r["id"], r["fold"]) for r in rows] != [(i, folds[i]) for i in t.ids]
        ):
            raise ValueError("Unexpected training diagnostic")
        by_query = defaultdict(list)
        for row in rows:
            by_query[t.data.rows[row["id"]]["files"]["query.sdf"]].append(row)
        jobs = [
            (kit, base, batch, [(n, j) for j, n in enumerate(NAMES)])
            for batch in by_query.values()
        ]
        scores = {}
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for k, batch in enumerate(pool.map(judge_batch, jobs), 1):
                scores.update((r["id"], r["evaluations"]) for r in batch)
                if k % 50 == 0:
                    print(
                        "Assessed",
                        k,
                        "groups of inputs,",
                        len(scores),
                        "cases",
                        flush=True,
                    )
        if set(t.ids) != set(scores):
            raise ValueError("Incomplete panel")
        lower = np.asarray(
            [prefix_hits([scores[i][n]["hit"] for n in NAMES]) for i in t.ids]
        )
        geometry = np.asarray(
            [[scores[i][n]["geometry"] for n in NAMES] for i in t.ids]
        )
        if not np.array_equal(
            geometry, np.array([r["distance"] for r in rows]) <= 2
        ) or np.any(lower & ~geometry):
            raise ValueError("Distance calculation differs from judge")
        groups = np.asarray([t.data.rows[i]["group"] for i in t.ids])
        report = {}
        for task in ("cross", "redock"):
            take = np.asarray([t.data.rows[i]["task"] == task for i in t.ids])
            tab = {}
            for label, ok in [("certified", lower), ("geometry", geometry)]:
                mean = np.mean(
                    [
                        ok[take & (groups == g)].mean(0)
                        for g in sorted(set(groups[take]))
                    ],
                    axis=0,
                )
                tab[label] = dict(
                    zip(
                        NAMES,
                        [
                            dict(cases=int(count), group=float(r))
                            for count, r in zip(ok[take].sum(0), mean, strict=True)
                        ],
                    )
                )
            report[task] = tab
            print(task, tab, flush=True)
        write(
            out,
            dict(
                data=t.provenance(),
                diagnostic=digest(meta),
                role=meta["role"],
                score_hash=digest(scores),
                metrics=report,
                source=sha(__file__),
            ),
        )
        write(out.with_suffix(".private.json"), scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["select", "assess"])
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    (select if a.action == "select" else assess)(a.kit, a.base, a.out, a.workers)
