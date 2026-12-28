"""Diagnostic only. How often did a better, physically valid choice exist?

Check every outer orientation passing the training distance screen, with a
buffer at the threshold. Never expose the resulting labels to a predictor.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing
import numpy as np

from research.rapids import channel, delta, physical
from research.tributary.kit import Training, digest, load, sha, write


def assess(job):
    kit, root, batch = job
    output = []
    for r, positions, distances in batch:
        take = [
            (str(n), j)
            for n, (j, d) in enumerate(zip(positions, distances, strict=True))
            if d <= 2.001 or n == 0
        ]
        v = physical.judge_batch((kit, root, [r], take))[0]
        hits = []
        for n, d in enumerate(distances):
            if str(n) in v["evaluations"]:
                result = v["evaluations"][str(n)]
                if result["geometry"] != (d <= 2.0):
                    raise ValueError(
                        "Distance screen disagrees with physical evaluator"
                    )
                hits.append(result["hit"])
            else:
                hits.append(False)
        output.append(
            (
                r["id"],
                dict(
                    hits=hits,
                    first=v["evaluations"]["0"],
                    geometry=[d <= 2.0 for d in distances],
                    checks=len(take),
                ),
            )
        )
    return output


def run(kit, root, out, workers):
    with Training(kit) as t:
        folder = root / "jasper"
        meta, rows = delta.records(t, folder)
        labels, values = delta.records(t, folder / "channel")
        prior = load(root / "paired-pb/manifest.json")
        scores = load(root / "paired-pb/scores.json")
        if (
            labels["pool"] != digest(meta)
            or labels["source"] != sha(channel.__file__)
            or labels["key"] != "xyz"
            or prior["data"] != t.provenance()
            or prior["input"] != digest(load(root / "paired-ring/manifest.json"))
            or prior["scores"] != digest(scores)
            or prior["source"] != sha(physical.__file__)
        ):
            raise ValueError("Unverified training data")
        folds = {i: k for k, (_, ids) in enumerate(t.folds, 1) for i in ids}
        batches = defaultdict(list)
        for r, v in zip(rows, values, strict=True):
            i = r["id"]
            path = folder / (i + ".npz")
            if (
                r["fold"] != folds[i]
                or r["sha256"] != v["pool_sha256"]
                or path.is_symlink()
                or sha(path) != r["sha256"]
            ):
                raise ValueError("Wrong assignments")
            with np.load(path, allow_pickle=False) as f:
                outer = f["outer"]
            positions = np.flatnonzero(outer == r["fold"])
            d = np.asarray(v["rmsd"])[positions]
            if (
                len(outer) != r["poses"]
                or len(v["rmsd"]) != len(outer)
                or not 1 <= len(d) <= 9
                or not np.isfinite(d).all()
            ):
                raise ValueError("Missing distances")
            batches[t.data.rows[i]["files"]["query.sdf"]].append(
                (r, positions.tolist(), d.tolist())
            )
        jobs = [(kit, folder, b) for b in batches.values()]
        results = {}
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as ex:
            for j, batch in enumerate(ex.map(assess, jobs), 1):
                results.update(batch)
                if j % 100 == 0:
                    print(
                        j, "of", len(jobs), "inputs", len(results), "cases", flush=True
                    )
        if len(scores) != len(results) or any(
            results[s["id"]]["first"] != s["evaluations"]["wick"] for s in scores
        ):
            raise ValueError("Different Jade outcomes")
        metrics = {}
        for task in ("cross", "redock"):
            ids = [i for i in t.ids if t.data.rows[i]["task"] == task]
            groups = np.asarray([t.data.rows[i]["group"] for i in ids])
            table = {}
            for n in (1, 2, 3, 5, 9):
                y = np.array([any(results[i]["hits"][:n]) for i in ids])
                potential = sum(any(results[i]["geometry"][:n]) for i in ids)
                table[str(n)] = dict(
                    cases=int(y.sum()),
                    geometry=potential,
                    group=float(
                        np.mean([y[groups == g].mean() for g in sorted(set(groups))])
                    ),
                )
            print(task, table)
            metrics[task] = table
        write(out.with_suffix(".private.json"), results)
        write(
            out,
            dict(
                data=t.provenance(),
                input=digest(meta),
                channel=digest(labels),
                source=sha(__file__),
                judge=sha(physical.__file__),
                baseline=digest(prior),
                metrics=metrics,
                checks=sum(r["checks"] for r in results.values()),
                role="training_label_oracle",
                scores=digest(results),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=8)
    run(**vars(p.parse_args()))
