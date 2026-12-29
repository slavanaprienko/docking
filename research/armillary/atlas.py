"""Build a local interactive comparison from the public training counts."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path

from . import ledger, audit

HERE = Path(__file__).resolve().parent
TASKS = ("cross", "redock")
FIELDS = (
    "valid",
    "within_1",
    "group_pct",
    "delta_pp",
    "delta_low",
    "delta_high",
    "gain",
    "loss",
    "folds_up",
    "other_delta_pp",
    "singleton_net",
    "low",
    "high",
)


def checked(folder):
    """Rebuild the complete published table before extracting eligible comparisons."""
    with gzip.open(folder / "groups.json.gz", "rt", encoding="utf8") as f:
        store = json.load(f)
    rows = list(ledger.recap(store))
    expected = io.StringIO()
    writer = csv.DictWriter(expected, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if expected.getvalue().encode() != (folder / "study.csv").read_bytes():
        raise ValueError("Training results do not reproduce")
    return store, rows


def collect(store, rows):
    entries = []
    qualified = {
        (r["study"], r["method"]): i for i, r in enumerate(audit.rank(store, rows), 1)
    }
    for row, record in zip(rows, store["rows"], strict=True):
        if row["kind"] != "prediction":
            continue
        data = dict(
            study=row["study"],
            name=row["method"],
            parameters=row["coefficients"],
            eligible=row["gate"],
            priority=qualified.get((row["study"], row["method"])),
        )
        other = audit.control((row["study"], row["method"]))
        if other is not None:
            data["repeated"] = list(other)
        for task in TASKS:
            hits = [r[0] for r in record["paired"][task]]
            measures = {k: row[f"{task}_{k}"] for k in FIELDS}
            if sum(hits) != measures["valid"] or any(
                h < 0 or h > size
                for h, (size, _) in zip(hits, store["groups"][task], strict=True)
            ):
                raise ValueError("Inconsistent group outcomes")
            data[task] = dict(**measures, hits=hits)
        entries.append(data)
    if sum(r["study"] == "bounds" and r["name"] == "truss" for r in entries) != 1:
        raise ValueError("Missing Truss results")
    return dict(groups=store["groups"], rows=entries)


def render(data):
    raw = json.dumps(
        data, allow_nan=False, separators=(",", ":"), sort_keys=True, ensure_ascii=True
    )
    markup = (HERE / "atlas.html.in").read_text(encoding="utf8")
    if markup.count("@@ROWS@@") != 1:
        raise ValueError("Missing data slot")
    return markup.replace("@@ROWS@@", raw.replace("<", r"\u003c"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    data = collect(*checked(HERE / "evidence"))
    with a.output.open("x", encoding="utf8") as f:
        f.write(render(data))
    print(len(data["rows"]), "training comparisons")


if __name__ == "__main__":
    main()
