"""Evaluate different winners once per case with the registered physical judge.

For each case, prove that choice zero is identical to the parent's coordinates
and that every repeated index is the same pose. The parent evaluation may
finish independently. Its records are checked again before aggregation.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from time import monotonic

import numpy as np

from research.rapids import physical, delta
from research.tributary.kit import Training, digest, sha, load, write


def separate(poses, reference, choices):
    if (
        len(poses) != len(choices)
        or not choices
        or choices[0] != 0
        or not np.array_equal(poses[0], reference)
        or any(type(k) is not int or not 0 <= k < 9 for k in choices)
    ):
        raise ValueError("Different parent or invalid index")
    seen = {0: 0}
    for j, k in enumerate(choices):
        prior = seen.setdefault(k, j)
        if not np.array_equal(poses[j], poses[prior]):
            raise ValueError("Duplicated choice changed")
    return [(str(k), i) for k, i in seen.items() if k != 0]


def evaluate(task):
    kit, folder, row, take = task
    return physical.judge_batch((kit, folder, [row], take))[0]


def run(kit, root, out, workers):
    with Training(kit) as t:
        ref = root / "dovetail"
        folder = root / "braid"
        meta, rows = delta.records(t, folder)
        control, before = delta.records(t, ref)
        j = control["names"].index("strong")
        fold = {i: k for k, (_, ids) in enumerate(t.folds, 1) for i in ids}
        if meta["names"][0] != "strong" or len(meta["names"]) != len(
            set(meta["names"])
        ):
            raise ValueError("Unknown reference")
        changed = []
        for row, prior in zip(rows, before, strict=True):
            key = row["id"]
            if (
                row["fold"] != fold[key]
                or prior["fold"] != row["fold"]
                or row["poses"] != len(meta["names"])
            ):
                raise ValueError("Changed fold or missing choice")
            take = separate(
                delta.read(folder, row), delta.read(ref, prior)[j], row["choices"]
            )
            if take:
                changed.append((kit, folder, row, take))
        start = monotonic()
        print(
            "Identical controls",
            len(rows),
            "changed cases",
            len(changed),
            "additional evaluations",
            sum(len(item[3]) for item in changed),
            flush=True,
        )
        values = []
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for n, r in enumerate(pool.map(evaluate, changed), 1):
                values.append(r)
                if n % 100 == 0:
                    print(n, len(changed), round(monotonic() - start, 1), flush=True)
        write(out.with_suffix(".private.json"), values)
        write(
            out,
            dict(
                data=t.provenance(),
                source=sha(__file__),
                input=digest(meta),
                parent=digest(control),
                scores=digest(values),
                judge=sha(physical.__file__),
                cases=len(values),
                checks=sum(len(v["evaluations"]) for v in values),
            ),
        )
        print("Finished changed placements", flush=True)


def checked(t, root):
    meta, entries = delta.records(t, root / "braid")
    parent, _ = delta.records(t, root / "dovetail")
    scores = load(root / "dovetail-pb/scores.json")
    header = load(root / "dovetail-pb/manifest.json")
    cert = load(root / "splice.json")
    extra = load(root / "splice.private.json")
    if (
        cert["data"] != t.provenance()
        or cert["source"] != sha(__file__)
        or cert["input"] != digest(meta)
        or cert["parent"] != digest(parent)
        or header["input"] != cert["parent"]
        or cert["judge"] != sha(physical.__file__)
        or header["source"] != cert["judge"]
        or header["data"] != t.provenance()
        or header["scores"] != digest(scores)
        or cert["scores"] != digest(extra)
        or cert["cases"] != len(extra)
        or cert["checks"] != sum(len(v["evaluations"]) for v in extra)
    ):
        raise ValueError("Different assessment ancestry")
    changed = {v["id"]: v["evaluations"] for v in extra}
    if len(changed) != len(extra):
        raise ValueError("Duplicate evaluation")
    rows = []
    for use, prior in zip(entries, scores, strict=True):
        i = use["id"]
        verdicts = {"0": prior["evaluations"]["strong"], **changed.pop(i, {})}
        if (
            prior["id"] != i
            or use["choices"][0] != 0
            or set(verdicts) != {str(k) for k in use["choices"]}
            or verdicts["0"] != prior["evaluations"]["strong"]
        ):
            raise ValueError("Unmatched selection")
        values = {
            n: verdicts[str(k)]
            for n, k in zip(meta["names"], use["choices"], strict=True)
        }
        for v in values.values():
            good = v["rmsd"] is not None and 0 <= v["rmsd"] <= 2.0
            if v["geometry"] is not good or v["hit"] is not (good and not v["failed"]):
                raise ValueError("Wrong physical endpoint")
        rows.append(dict(id=i, evaluations=values))
    if changed:
        raise ValueError("Foreign cases")
    metrics = {
        name: {
            task: physical.summarize(t, rows, name, task)
            for task in ("cross", "redock")
        }
        for name in meta["names"]
    }
    return rows, dict(
        source=sha(__file__),
        judge=cert["judge"],
        base=digest(header),
        certificate=digest(cert),
        metrics=metrics,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=5)
    run(**vars(p.parse_args()))
