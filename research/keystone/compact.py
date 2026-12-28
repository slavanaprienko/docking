"""Archive the unabridged, anonymous training ledger and a sortable CSV."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from research.tributary.kit import load


def summary(item):
    row = {k: item[k] for k in ("stage", "method", "metric", "parameters", "qualifies")}
    for task in ("cross", "redock"):
        stats = item[task]
        diff = stats["versus_jade"]

        def points(v):
            return f"{100 * v:.5f}"

        values = dict(
            hits=stats["hits"],
            cases=stats["cases"],
            group_pct=points(stats["group"]),
            one_angstrom=stats["within_1"],
            delta_pp=points(diff["group_difference"]),
            low_pp=points(diff["interval"][0]),
            high_pp=points(diff["interval"][1]),
            gained=diff["gains"],
            lost=diff["losses"],
            groups_up=diff["groups_up"],
            groups_down=diff["groups_down"],
            folds_up=sum(r["delta"] > 0.0 for r in stats["folds"]),
        )
        row.update({task + "_" + key: v for key, v in values.items()})
    return row


def compress(value, out):
    # Avoid embedding the file path and creation time in the archive.
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if any(token in data for token in ('"hw_', "/Users/", "/work/", "/home/", "@")):
        raise ValueError("Unexpected private identifier or path")
    with out.open("xb") as f:
        with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
            z.write(data.encode("utf-8"))


def export(ledger, impact, soundings, out):
    data = load(ledger)
    study = load(impact)
    causes = load(soundings)
    if data["training"] != study["training"] or data["training"] != causes["data"]:
        raise ValueError("Different training panels")
    out.mkdir(exist_ok=True)
    rows = [summary(u) for u in data["results"]]
    with (out / "trials.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    compress(data, out / "folds.json.gz")
    compress(study, out / "impact.json.gz")
    compress(causes, out / "soundings.json.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("ledger", "impact", "soundings", "out"):
        p.add_argument(key, type=Path)
    export(**vars(p.parse_args()))
