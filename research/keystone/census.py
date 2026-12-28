"""Audit the full physical assessments against Jade on unchanged training folds.

Output contains no molecule identifiers. All inferential statements are
paired by protein group. Intervals are descriptive after model selection.
"""

import argparse
from pathlib import Path

import numpy as np

from research.tributary.kit import Training, load, write, sha, digest
from research.tributary import audit, training
from research.rapids import compare, channel, physical
from research.tributary.physical import summarize
from research.quartz import verify, ledger
from research.quartz import compare as screen

BASE = "b75fe651a4612403f2f70cb1243ff48e151fc4328fe3cff8f1fb1265cd7203e2"


def parameters(series, key, meta, root):
    if key == "jade" or series == "concert":
        return 679
    if series == "dovetail":
        name = key.removesuffix("-select")
        base = {"jade": 679, "foil": 679, "rigid": 881, "mixed": 915 + 373}.get(
            name, 915
        )
        return base + (250 if key.endswith("-select") else 0)
    if series == "gyre":
        return load(root / "gyre-fit.json")["folds"]["1"]["models"][key.split("-")[0]][
            "parameters"
        ]
    return meta["parameters"][key]


def geometry(t, folder):
    m = load(folder / "manifest.json")
    rows = audit.roster(t, folder, m)
    h, labels = training.checked_table(folder / "channel", t, m, rows)
    data = load(folder / "screen.json")
    assigned = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
    if not (
        m["data"] == t.provenance()
        and data["input"] == digest(m)
        and data["labels"] == digest(h)
        and data["source"] == sha(screen.__file__)
        and h["source"] == sha(channel.__file__)
        and h["key"] == "xyz"
        and set(m["names"]) == set(data["metrics"])
        and len(set(m["names"])) == len(m["names"])
        and all(
            r["fold"] == assigned[r["id"]] and r["poses"] == len(m["names"])
            for r in rows
        )
    ):
        raise ValueError("Changed predictions or target roster")
    d = np.array([r["rmsd"] for r in labels])
    if (
        d.shape != (len(t.ids), len(m["names"]))
        or not np.isfinite(d).all()
        or np.min(d) < 0
    ):
        raise ValueError("Incomplete screen")
    return m, data, d


def collect(t, root, series, base):
    path = root / series
    m, geo, dist = geometry(t, path)
    if series == "braid":
        from . import splice

        rows, proof = splice.checked(t, root)
    elif series == "fanfare":
        from . import reprise

        rows, proof = reprise.checked(t, root)
    else:
        rows, proof = compare.checked(t, root / (series + "-pb"), path)
        if proof["source"] != sha(physical.__file__):
            raise ValueError("Expected a complete physical evaluation")
    stats = {}
    signals = {}
    for method, ref in proof["metrics"].items():
        record, hits = ledger.profile(t, base, rows, method)
        ix = m["names"].index(method)
        assessed = np.array([r["evaluations"][method]["geometry"] for r in rows])
        if not np.array_equal(assessed, dist[:, ix] <= 2.0):
            raise ValueError(f"Geometry and physical evaluation differ for {method}")
        if method == "jade" and hits != base:
            raise ValueError("Different Jade control")
        for task, v in ref.items():
            if (
                v != summarize(t, rows, method, task)
                or v["geometry"]
                != geo["metrics"][method]["geometry"][task]["2"]["hits"]
            ):
                raise ValueError("Incorrect assessment")
        n = parameters(series, method, m, root)
        if type(n) is not int or n > 2000:
            raise ValueError("Unexpected parameter count")
        stats[method] = dict(**record, parameters=n, qualifies=verify.qualify(record))
        signals[method] = hits
        signals[method + ".strict"] = ledger.strict_hits(rows, method)
    return dict(poses=digest(m), score=digest(proof), results=stats), signals


def show(series, method, stat):
    c = stat["cross"]
    v = c["versus_jade"]
    a, b = v["interval"]
    up = sum(r["delta"] > 0 for r in c["folds"])
    print(
        f"{series}/{method} {stat['parameters']} {c['group']:.3%} {c['hits']}/{c['cases']} strict {c['within_1']} redock {stat['redock']['group']:.2%} wins {v['gains']} losses {v['losses']} [{100 * a:+.2f},{100 * b:+.2f}] folds {up}/5 gate {stat['qualifies']}",
        flush=True,
    )


def run(kit, control, root, series, out=None):
    with Training(kit) as t:
        origin, proof = ledger.baseline(t, control)
        if digest(proof) != BASE:
            raise ValueError("Wrong base")
        base = {r["id"]: r["evaluations"]["wick"]["hit"] for r in origin}
        sets = {}
        hits = {"jade": base, "jade.strict": ledger.strict_hits(origin, "wick")}
        for stage in series:
            sets[stage], pair = collect(t, root, stage, base)
            for k, v in sets[stage]["results"].items():
                show(stage, k, v)
            hits.update({stage + "/" + name: a for name, a in pair.items()})
        if out is not None:
            grouped = compare.group_counts(t, hits)
            grouped.pop("profiles")
            for task in ("cross", "redock"):
                folds = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
                bins = {}
                for i, r in t.data.rows.items():
                    if (
                        r["task"] == task
                        and bins.setdefault(r["group"], folds[i]) != folds[i]
                    ):
                        raise ValueError("Split group")
                grouped[task + "_folds"] = [bins[key] for key in sorted(bins)]
            write(
                out,
                dict(
                    train=t.provenance(),
                    control=BASE,
                    source=sha(__file__),
                    scores=sets,
                    groups=grouped,
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "control", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("series", nargs="+")
    p.add_argument("--out", type=Path)
    run(**vars(p.parse_args()))
