"""Verify every first pose in the ring-size subset, including failed embeddings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import multiprocessing
from pathlib import Path

from research.tributary.kit import Training, digest, load, sha, write
from research.rapids import physical, delta


def run(kit, root, out, workers):
    with Training(kit) as t:
        folder = root / "chaplet"
        meta, rows = delta.records(t, folder)
        cache = physical.read_records(folder / "starts")
        ref = load(root / "circlet.json")
        if (
            digest(cache) != meta["shapes"]
            or digest(meta) != ref["input"]
            or ref["data"] != t.provenance()
        ):
            raise ValueError("Different ensemble")
        ring = {r["id"] for r in cache if r["selected"] >= 0}
        cases = [r for r in rows if t.data.rows[r["id"]]["files"]["query.sdf"] in ring]
        if cases != [r for r in rows if "pool" in r]:
            raise ValueError("Wrong ring subset")
        selected = list(zip(meta["names"], range(len(meta["names"])), strict=True))
        groups = {}
        for row in cases:
            groups.setdefault(t.data.rows[row["id"]]["files"]["query.sdf"], []).append(
                row
            )
        jobs = [(t.path, folder, rs, selected) for rs in groups.values()]
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as ex:
            by_id = {
                r["id"]: r
                for batch in ex.map(physical.judge_batch, jobs)
                for r in batch
            }
        results = [by_id[r["id"]] for r in cases]
        summary = {}
        for task, control in ref["report"].items():
            records = [r for r in results if t.data.rows[r["id"]]["task"] == task]
            delta.require(len(records) == control["cases"])
            summary[task] = {}
            for method, _ in selected:
                scores = [r["evaluations"][method] for r in records]
                failed = Counter(
                    k for r in scores if r["geometry"] for k in r["failed"]
                )
                summary[task][method] = dict(
                    n=len(scores),
                    geometry=sum(r["geometry"] for r in scores),
                    valid=sum(r["hit"] for r in scores),
                    failed_among_close=dict(failed),
                    unscored=sum(r["rmsd"] is None for r in scores),
                )
            print(task, summary[task], flush=True)
        write(out.with_suffix(".private.json"), results)
        write(
            out,
            dict(
                source=sha(__file__),
                judge=sha(physical.__file__),
                data=t.provenance(),
                input=digest(meta),
                control=digest(ref),
                report=summary,
                scores=digest(results),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
