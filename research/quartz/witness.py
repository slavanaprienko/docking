"""Check for a physically valid hit in each fixed training shortlist.

Reuse only exact successful coordinates in the same example. Check other
possibilities one at a time until a witness passes or the geometric screen
rules out all remaining positions. No result is a prediction.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import numpy as np

from research.rapids import channel, delta, physical
from research.tributary.kit import Training, digest, load, sha, write
from . import funnel


NAMES = ("score", "support", "distinct")
ORDER = tuple(before + n for before in ("raw_", "moved_") for n in NAMES)


def lists(row):
    n = row["poses"] // 2
    table = row["table"]
    if row["poses"] != 2 * n or set(table) != set(NAMES):
        raise ValueError("Incorrect paired pose counts")
    for name, ids in table.items():
        if not (
            1 <= len(ids) <= 9
            and len(set(ids)) == len(ids)
            and min(ids) >= 0
            and max(ids) < n
        ):
            raise ValueError("Invalid shortlist")
        if name != "distinct" and len(ids) != min(9, n):
            raise ValueError("Truncated control")
    if table["support"][0] != table["distinct"][0]:
        raise ValueError("Diversity test changed the first pose")
    return {
        prefix + name: [j + offset for j in table[name]]
        for prefix, offset in (("raw_", 0), ("moved_", n))
        for name in NAMES
    }


def test_batch(job):
    kit, root, batch = job
    output = {}
    for row, labels, old, valid, prior, passed in batch:
        key = row["id"]
        proposals = lists(row)
        dist = np.array(labels)
        coords = delta.read(root / "lists", row)
        raw = delta.read(root / "funnel", old)
        other = delta.read(root / "jasper", prior)
        with np.load(root / "jasper" / (key + ".npz"), allow_pickle=False) as file:
            chosen = other[file["outer"] == row["fold"]]
        if (
            len(chosen) != len(passed)
            or not np.array_equal(chosen, coords[proposals["moved_distinct"]])
            or len(dist) != len(coords)
            or not np.isfinite(dist).all()
        ):
            raise ValueError("Check-fold choices changed")
        references = [x for x, ok in zip(raw, valid, strict=True) if ok]
        references.extend(x for x, ok in zip(chosen, passed, strict=True) if ok)
        known = set()
        for p in references:
            known.update(np.flatnonzero((coords == p).all((1, 2))).tolist())
        if any(dist[j] > 2.0 for j in known):
            raise ValueError(
                "Reused coordinates disagree with the distance calculation"
            )
        accepted = set(known)
        rejected = set()
        eligible = set(np.flatnonzero(dist <= 2.001).tolist())
        while True:
            required = set()
            for ids in proposals.values():
                if accepted.intersection(ids):
                    continue
                candidates = eligible.intersection(ids) - rejected
                if candidates:
                    required.add(min(candidates, key=lambda j: (dist[j], j)))
            if not required:
                break
            selected = [(str(j), j) for j in sorted(required)]
            values = physical.judge_batch((kit, root / "lists", [row], selected))[0][
                "evaluations"
            ]
            for j in required:
                v = values[str(j)]
                if v["geometry"] != (dist[j] <= 2.0):
                    raise ValueError("Screen and evaluator disagree")
                (accepted if v["hit"] else rejected).add(j)
        result = {m: any(j in accepted for j in ids) for m, ids in proposals.items()}
        if result["moved_distinct"] != any(passed):
            raise ValueError("Inconsistent refined successes")
        output[key] = dict(
            success=result,
            extra_checks=len(accepted - known) + len(rejected),
            verified=sorted(accepted),
            reused=sorted(known),
            failed=sorted(rejected),
        )
    return output


def run(kit, root, out, workers):
    with Training(kit) as t:
        folder = root / "lists"
        meta, rows = delta.records(t, folder)
        c, labels = delta.records(t, folder / "channel")
        raw = load(root / "funnel/diagnostic.json")
        old = load(root / "funnel.json")
        raw_scores = load(root / "funnel.private.json")
        j, proposals = delta.records(t, root / "jasper")
        prior = load(root / "prospect.json")
        outcomes = load(root / "prospect.private.json")
        if (
            meta["role"] != "training_shortlists"
            or meta["source"] != sha(Path(__file__).with_name("shortlist.py"))
            or meta["selectors"] != sha(funnel.__file__)
            or c["source"] != sha(channel.__file__)
            or c["key"] != "xyz"
            or c["pool"] != digest(meta)
            or meta["matches"] != digest(proposals)
            or prior["input"] != digest(j)
            or prior["source"] != sha(Path(__file__).with_name("prospect.py"))
            or prior["judge"] != sha(physical.__file__)
            or prior["scores"] != digest(outcomes)
            or old["data"] != t.provenance()
            or old["diagnostic"] != digest(raw)
            or old["source"] != sha(funnel.__file__)
            or old["score_hash"] != digest(raw_scores)
            or raw["names"] != list(funnel.NAMES)
        ):
            raise ValueError("Unknown shortlist provenance")
        folds = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
        batches = defaultdict(list)
        for r, label, prev, p in zip(rows, labels, raw["rows"], proposals, strict=True):
            i = r["id"]
            if not (
                folds[i] == r["fold"] == prev["fold"] == p["fold"]
                and i == prev["id"] == p["id"] == label["id"]
                and label["pool_sha256"] == r["sha256"]
            ):
                raise ValueError("Wrong check side")
            valid = [raw_scores[i][name]["hit"] for name in funnel.NAMES]
            batches[t.data.rows[i]["files"]["query.sdf"]].append(
                (r, label["rmsd"], prev, valid, p, outcomes[i]["hits"])
            )
        jobs = [(kit, root, batch) for batch in batches.values()]
        results = {}
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as ex:
            for k, z in enumerate(ex.map(test_batch, jobs), 1):
                results.update(z)
                if k % 100 == 0:
                    print(k, len(jobs), len(results), "cases", flush=True)
        if set(results) != set(t.ids):
            raise ValueError("Incomplete diagnostics")
        for task in ("cross", "redock"):
            ids = [i for i in t.ids if t.data.rows[i]["task"] == task]
            print(
                task,
                {n: sum(results[i]["success"][n] for i in ids) for n in ORDER},
                flush=True,
            )
        write(out.with_suffix(".private.json"), results)
        write(
            out,
            dict(
                data=t.provenance(),
                role="training_label_oracle",
                input=digest(meta),
                labels=digest(c),
                source=sha(__file__),
                judge=sha(physical.__file__),
                raw=digest(old),
                refined=digest(prior),
                proof=digest(results),
                extra_checks=sum(v["extra_checks"] for v in results.values()),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "root", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--workers", type=int, default=10)
    run(**vars(p.parse_args()))
