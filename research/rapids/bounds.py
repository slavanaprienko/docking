"""Measure whether search generated a usable pose on training cases.

This diagnostic deliberately sees the training target. It is neither a
predictor nor a fitted model. It cannot be read as a fold submission. The
closest retained candidate provides a lower bound on joint coverage, as
another candidate can pass even when the closest one fails a physical check.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np

from research.tributary.kit import Training, digest, sha, load, write
from . import physical

POOLS = ("first", "reach", "runoff", "gorge")
NAMES = ("two", "four")


def select(kit, base, out):
    from research.tributary.sample import validate_store, read_case, numeric_save
    from .current import registered

    with Training(kit) as t:
        distances = {}
        sources = {}
        inputs = {}
        for name in POOLS:
            raw, rows = validate_store(base / name, t)
            if raw["fitted"]:
                raise ValueError("Expected an unlabeled search")
            d, label = registered(t, base / name)
            sources[name] = {r["id"]: r for r in rows}
            distances[name] = d
            inputs[name] = dict(pool=digest(raw), labels=label)
        out.mkdir(exist_ok=False)
        rows = []
        for i in t.ids:
            best = []
            for name in POOLS:
                k = int(distances[name][i].argmin())
                best.append((distances[name][i][k], name, k))
            positions = []
            rmsd = []
            for d, name, k in (min(best[:2]), min(best)):
                xyz = read_case(base / name, sources[name][i])["xyz"][k]
                positions.append(xyz)
                rmsd.append(float(d))
            fp = numeric_save(out / (i + ".npz"), xyz=np.stack(positions))
            rows.append(dict(id=i, sha256=fp, poses=2, distance=rmsd))
        write(
            out / "diagnostic.json",
            dict(
                role="training_label_oracle",
                data=t.provenance(),
                inputs=inputs,
                source=sha(__file__),
                rows=rows,
            ),
        )


def assess(kit, folder, out, workers):
    start = monotonic()
    with Training(kit) as t:
        meta = load(folder / "diagnostic.json")
        if (
            meta["role"] != "training_label_oracle"
            or meta["data"] != t.provenance()
            or meta["source"] != sha(__file__)
            or [r["id"] for r in meta["rows"]] != t.ids
        ):
            raise ValueError("Wrong training data or diagnostic")
        batches = defaultdict(list)
        for r in meta["rows"]:
            batches[t.data.rows[r["id"]]["files"]["query.sdf"]].append(r)
        selected = [(name, i) for i, name in enumerate(NAMES)]
        jobs = [(kit, folder, rows, selected) for rows in batches.values()]
        scores = {}
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for k, values in enumerate(pool.map(physical.judge_batch, jobs), 1):
                scores.update((r["id"], r) for r in values)
                if k % 50 == 0:
                    print(k, len(scores), round(monotonic() - start, 1), flush=True)
        results = [scores[i] for i in t.ids]
        mismatch = 0
        for row, labels in zip(results, meta["rows"], strict=True):
            for j, name in enumerate(NAMES):
                mismatch += row["evaluations"][name]["geometry"] != (
                    labels["distance"][j] <= 2.0
                )
        # The four-pool union necessarily includes the two-pool poses, even
        # when a closer placement fails one of the physical checks.
        tag = "either"
        for r in results:
            a, b = [r["evaluations"][n] for n in NAMES]
            r["evaluations"][tag] = b if b["hit"] or not a["hit"] else a
        table = {
            name: {
                task: physical.summarize(t, results, name, task)
                for task in ("cross", "redock")
            }
            for name in (*NAMES, tag)
        }
        write(
            out,
            dict(
                role=meta["role"],
                input=digest(meta),
                inputs=meta["inputs"],
                data=t.provenance(),
                source=sha(__file__),
                judge=sha(physical.__file__),
                results=digest(results),
                summary=table,
                threshold_disagreements=int(mismatch),
            ),
        )
        for key, values in table.items():
            v = values["cross"]
            print(key, v["geometry"], v["hits"], v["group"], flush=True)
        print("Distance threshold differences", mismatch)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("select", "assess"))
    p.add_argument("kit", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.action == "select":
        select(args.kit, args.source, args.out)
    else:
        assess(args.kit, args.source, args.out, args.workers)
