"""Replay the per-assay comparisons for pose evidence in screening."""

from pathlib import Path
import csv
import numpy as np
from .screen_stats import compare


def main():
    root = Path(__file__).resolve().parent
    with (root / "activity.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "screen.csv").open() as f:
        base = {
            r["assay"]: r
            for r in csv.DictReader(f)
            if r["panel"] == "full" and r["method"] == "new"
        }
    with (root / "activity_ceiling.csv").open() as f:
        ceiling = list(csv.DictReader(f))
    if len(ceiling) != len(base) or {r["assay"] for r in ceiling} != set(base):
        raise ValueError("Missing or duplicate assay")
    for row in ceiling:
        ref = base[row["assay"]]
        a = {k: int(v) for k, v in row.items() if k != "assay"}
        if (
            any(
                a[k] != int(ref[v])
                for k, v in [
                    ("base", "hits"),
                    ("active", "actives"),
                    ("slots", "cutoff"),
                ]
            )
            or not 0 <= a["available_active"] <= min(a["active"], a["available"])
            or not 0 <= a["movable"] <= min(a["slots"], a["available"])
            or not 0 <= a["locked_hits"] <= a["slots"] - a["movable"]
            or a["bound"] != a["locked_hits"] + min(a["available_active"], a["movable"])
            or not a["locked_hits"] <= a["base"] <= a["bound"] <= a["active"]
        ):
            raise ValueError(f"Invalid shortlist bound for {row['assay']}")
    print({k: sum(int(r[k]) for r in ceiling) for k in ceiling[0] if k != "assay"})
    for r in rows:
        if (
            r["panel"] != "full"
            or r["assay"] not in base
            or r["method"] == "new"
            and r != base[r["assay"]]
        ):
            raise ValueError("Unexpected validation baseline")
    for m in (
        "new",
        "combined",
        "shell",
        "contest",
        "displaced",
        "reverse",
        "paired",
        "paired_displaced",
    ):
        sub = [r for r in rows if r["method"] == m]
        if len(sub) != 9 or {r["assay"] for r in sub} != set(base):
            raise ValueError("Assay coverage mismatch")
        proteins = sorted({r["target"] for r in sub})
        ap = np.mean(
            [
                np.mean([float(r["ap"]) for r in sub if r["target"] == p])
                for p in proteins
            ]
        )
        print(
            m,
            *[sum(int(r[k]) for r in sub) for k in ("hits", "hits_0_1")],
            round(ap, 6),
        )
        if m != "new":
            keys, d, change, ci = compare(rows, m, "new")
            print(dict(zip(keys, d[:, 0].astype(int).tolist())), change, ci[:, 0])


if __name__ == "__main__":
    main()
