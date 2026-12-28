"""Audit joint endpoints from purged predictions. Export aggregates, never input IDs."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from research.tributary.audit import FLINT, TASKS, require, roster
from research.tributary.diagnose import paired
from research.tributary.kit import Training, digest, load, write, sha
from research.tributary.physical import summarize
from . import physical, delta


def checked(t, scored, source, expected=None, priors=None):
    proof = load(scored / "manifest.json")
    if expected is not None:
        require(digest(proof) == expected, scored)
    else:
        meta = load(source / "manifest.json")
        require(
            meta["data"] == proof["data"] == t.provenance()
            and digest(meta) == proof["input"]
            and proof["source"] in (sha(physical.__file__), sha(delta.__file__)),
            scored,
        )
        rows = roster(t, source, meta)
        assigned = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
        require(
            all(
                r["fold"] == assigned[r["id"]] and r["poses"] == len(meta["names"])
                for r in rows
            ),
            "prediction fold",
        )
        require(set(proof["metrics"]) <= set(meta["names"]), "different predictions")
        changed = {r["id"]: r.get("changed") for r in rows}
    if "scores" in proof:
        rows = load(scored / "scores.json")
        require(
            digest(rows) == proof["scores"] and [r["id"] for r in rows] == t.ids, scored
        )
    else:
        rows = roster(t, scored, proof)
    if expected is None and proof["source"] == sha(delta.__file__):
        require(priors and proof["parent"] in priors, "need original full assessment")
        before, raw = priors[proof["parent"]]
        require(
            raw["input"] == meta["parent"]
            and proof["judge"] == raw["source"] == sha(physical.__file__)
            and proof["reused"] == len(rows) - meta["changed"]
            and all(type(v) is bool for v in changed.values())
            and sum(changed.values()) == meta["changed"],
            "wrong parent or coordinates",
        )
        for new, prev in zip(rows, before, strict=True):
            if not changed[new["id"]]:
                require(
                    new["evaluations"]["wick"] == prev["evaluations"][meta["method"]],
                    "reused measurement",
                )
    for r in rows:
        require(set(r["evaluations"]) == set(proof["metrics"]), "score keys")
        for v in r["evaluations"].values():
            ok = v["rmsd"] is not None and 0 <= v["rmsd"] <= 2.0
            require(
                v["geometry"] is ok and v["hit"] is (ok and not v["failed"]),
                "joint endpoint",
            )
    return rows, proof


def interval(rates):
    rng = np.random.default_rng(17)
    rates = np.array(rates)
    trials = rng.choice(rates, size=(10000, len(rates))).mean(axis=1)
    return np.quantile(trials, [0.025, 0.975]).tolist()


def group_counts(t, hits):
    counts = {}
    profiles = {}
    for task in TASKS:
        bins = defaultdict(list)
        for i, row in t.data.rows.items():
            if row["task"] == task:
                bins[row["group"]].append(i)
        counts[task] = [
            [len(ids)] + [sum(h[i] for i in ids) for h in hits.values()]
            for _, ids in sorted(bins.items())
        ]
        profiles[task] = [
            dict(Counter("".join(str(int(h[i])) for h in hits.values()) for i in ids))
            for _, ids in sorted(bins.items())
        ]
    return dict(columns=["cases", *hits], profiles=profiles, **counts)


def run(kit, previous, dest, proposals):
    baseline = load(Path(__file__).parents[1] / "tributary/evidence/folds/audit.json")
    prior = baseline["first"]["evidence"]
    origins = {
        "rank": (previous / "first-pb", None, FLINT, prior["first-pb"]),
        "shift": (previous / "corrected", None, "flint", prior["corrected"]),
    }
    for tag, root, scored, method in proposals:
        if tag in origins or not tag.isidentifier():
            raise ValueError("Each proposal needs a distinct short name")
        origins[tag] = (Path(scored), Path(root), method, None)
    with Training(kit) as t:
        require(t.provenance() == baseline["protocol"], "other training protocol")
        records = {}
        hits = {}
        evidence = {}
        cache = {}
        priors = {}
        for tag, (scored, source, method, receipt) in origins.items():
            key = (scored, source, receipt)
            if key not in cache:
                cache[key] = checked(t, scored, source, receipt, priors)
            rows, proof = cache[key]
            priors[digest(proof)] = (rows, proof)
            evidence[tag] = dict(
                method=method, manifest=digest(proof), entry=proof.get("input")
            )
            hits[tag] = {r["id"]: r["evaluations"][method]["hit"] for r in rows}
            metrics = {task: summarize(t, rows, method, task) for task in TASKS}
            require(metrics == proof["metrics"][method], "inconsistent summary")
            records[tag] = metrics
        counts = group_counts(t, hits)
        compare = {}
        groups = {i: r["group"] for i, r in t.data.rows.items()}
        for task in TASKS:
            ids = [i for i in t.ids if t.data.rows[i]["task"] == task]
            selected = set(ids)
            folds = [sorted(selected.intersection(check)) for _, check in t.folds]
            compare[task] = {}
            for j, tag in enumerate(hits, 1):
                rates = [r[j] / r[0] for r in counts[task]]
                stats = records[tag][task]
                stats["interval"] = interval(rates)
                stats["folds"] = []
                for fold_ids in folds:
                    per = defaultdict(list)
                    for i in fold_ids:
                        per[groups[i]].append(hits[tag][i])
                    stats["folds"].append(
                        dict(
                            cases=len(fold_ids),
                            groups=len(per),
                            hits=sum(hits[tag][i] for i in fold_ids),
                            group=float(np.mean([np.mean(v) for v in per.values()])),
                        )
                    )
                for other in list(hits)[: j - 1]:
                    compare[task][other + " to " + tag] = paired(
                        ids, groups, hits[other], hits[tag]
                    )
        out = dict(
            protocol=t.provenance(),
            evidence=evidence,
            metrics=records,
            paired=compare,
            counts=counts,
            bootstrap=dict(seed=17, draws=10000, unit="protein_group"),
        )
        if dest:
            write(dest, out)
        for tag, metrics in records.items():
            s = metrics["cross"]
            print(
                tag,
                round(s["group"] * 100, 3),
                s["hits"],
                s["geometry"],
                s["valid"],
                s["within_1"],
                round(metrics["redock"]["group"] * 100, 3),
                metrics["redock"]["hits"],
            )
        for task in TASKS:
            print(task, json.dumps(compare[task]["rank to " + list(hits)[-1]]))
        return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kit", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("--dest", type=Path)
    p.add_argument(
        "--case",
        dest="proposals",
        nargs=4,
        metavar=("NAME", "OOF", "SCORED", "SETTING"),
        action="append",
        required=True,
    )
    run(**vars(p.parse_args()))
