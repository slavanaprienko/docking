"""Tabulate every folded experiment, separating diagnostics from physical scores."""

import argparse
from pathlib import Path
import csv

from research.tributary.audit import require, roster
from research.tributary.kit import Training, load, digest, write, sha
from research.tributary.training import checked_table
from . import channel


def counts(values):
    row = []
    for task, n, g in (("cross", 3521, 92), ("redock", 948, 145)):
        v = values[task]
        require(v["n"] == n and v["groups"] == g, "partial experiment")
        row.extend((f"{v['2']['group']:.8f}", v["2"]["hits"], v["1"]["hits"]))
    return row


def energy(data):
    if "terms" in data:
        require(not data["final"], "full-data fit")
        for key, q in data["terms"].items():
            yield key, q["n"], q["metrics"]
    elif "ridges" in data:
        for key, q in data["trials"].items():
            for ridge, v in zip(data["ridges"], q["metrics"], strict=True):
                yield f"{key}-{ridge:g}", q["count"], v
    elif "trials" in data:
        for key, q in data["trials"].items():
            yield key, q["count"], q["metrics"]
    elif "methods" in data and "weights" in data:
        for key, q in data["metrics"].items():
            yield key, 373, q
    else:
        raise ValueError("No corresponding energy fit")


def survey(kit, base, out, ranking, screen):
    folder = Path(out)
    folder.mkdir(exist_ok=False)
    labels = [
        task + "_" + field
        for task in ("cross", "redock")
        for field in ("group_2A", "hits_2A", "hits_1A")
    ]
    with Training(kit) as t:
        proof = {}
        totals = {}
        with (folder / "ranking.csv").open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["experiment", "design", "score_coefficients", *labels])
            for name in ranking:
                m = load(base / name / "manifest.json")
                require(m["data"] == t.provenance(), name)
                proof[name] = digest(m)
                values = list(energy(m))
                for variant, p, metrics in values:
                    writer.writerow([name, variant, p, *counts(metrics)])
                totals[name] = len(values)
        with (folder / "screen.csv").open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                [
                    "experiment",
                    "design",
                    *["geometry_" + s for s in labels],
                    *["steric_" + s for s in labels],
                    "steric_flags",
                ]
            )
            folds = {i: k for k, (_, check) in enumerate(t.folds, 1) for i in check}
            for name in screen:
                root = base / name
                rec = load(root / "manifest.json")
                report = load(root / "diagnosis.json")
                rows = roster(t, root, rec)
                labels_meta, dist = checked_table(root / "channel", t, rec, rows)
                require(
                    report["archive"] == digest(rec)
                    and rec["data"] == t.provenance()
                    and labels_meta["source"] == sha(channel.__file__)
                    and report["targets"] == digest(labels_meta)
                    and set(report["methods"]) == set(rec["names"])
                    and all(r["fold"] == folds[r["id"]] for r in rows),
                    name,
                )
                proof[name] = dict(
                    search=digest(rec),
                    measurements=digest(labels_meta),
                    report=digest(report),
                )
                tasks = [t.data.rows[i]["task"] for i in t.ids]
                for j, variant in enumerate(rec["names"]):
                    q = report["methods"][variant]
                    raw = q["geometry"]
                    proxy = q["steric_screen"]
                    require(q["overlap"] == sum(not r["steric"][j] for r in rows), name)
                    for task in ("cross", "redock"):
                        for a in ("1", "2"):
                            close = [
                                i
                                for i, y in enumerate(dist)
                                if tasks[i] == task and y["rmsd"][j] <= int(a)
                            ]
                            require(
                                raw[task][a]["hits"] == len(close)
                                and proxy[task][a]["hits"]
                                == sum(rows[i]["steric"][j] for i in close),
                                name,
                            )
                    writer.writerow(
                        [name, variant, *counts(raw), *counts(proxy), q["overlap"]]
                    )
                totals[name] = len(rec["names"])
        write(
            folder / "survey.json",
            dict(
                training=t.provenance(),
                source=sha(__file__),
                counts=totals,
                inputs=proof,
                tables={f: sha(folder / f) for f in ("ranking.csv", "screen.csv")},
            ),
        )
        print(
            sum(totals[n] for n in ranking),
            "geometric designs and",
            sum(totals[n] for n in screen),
            "steric screens",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--ranking", nargs="+", required=True)
    p.add_argument("--screen", nargs="+", required=True)
    survey(**vars(p.parse_args()))
