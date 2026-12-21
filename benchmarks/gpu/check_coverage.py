"""Compare raw score order with greedy coverage on exactly the same 27 poses."""

from pathlib import Path
import sys
import csv
import numpy as np
from .check_panel import HERE, read, difference


def export(folder):
    rows = []
    for k, r in read(HERE / "partial.csv", "case").items():
        if not r["flags"]:
            rows.append([k, ""])
            continue
        with np.load(folder / (k + ".npz")) as z:
            scores = z["scores"]
            if scores.shape != (27,) or not np.isfinite(scores).all():
                raise ValueError(k)
            order = np.argsort(-scores, kind="stable")
            rows.append([k, " ".join(map(str, order[:9]))])
    with (HERE / "score_order.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "raw"])
        w.writerows(rows)


def check():
    ref = read(HERE / "partial.csv", "case")
    groups = read(HERE / "contrast_replay.csv", "case")
    raw = read(HERE / "score_order.csv", "case")
    if ref.keys() != raw.keys():
        raise ValueError("Cases differ")

    def hit(k, order, n):
        flags = ref[k]["flags"]
        ids = list(map(int, order.split()))
        if (
            len(ids) != (9 if flags else 0)
            or len(set(ids)) != len(ids)
            or any(i < 0 or i >= len(flags) for i in ids)
        ):
            raise ValueError(k)
        return int(any(flags[i] == "1" for i in ids[:n]))

    for task in ("cross", "self"):
        for lo, hi in ((0, 27), (1, 1), (2, 4), (5, 27)):
            ids = [
                k
                for k in ref
                if k.startswith(task + "-") and lo <= ref[k]["flags"].count("1") <= hi
            ]
            for n in (1, 9):
                x = np.array([hit(k, raw[k]["raw"], n) for k in ids])
                y = np.array([hit(k, ref[k]["mix"], n) for k in ids])
                np.testing.assert_array_equal(
                    y, [int(groups[k]["mix" + str(n)]) for k in ids]
                )
                print(
                    task,
                    lo,
                    hi,
                    len(ids),
                    n,
                    "raw",
                    sum(x),
                    "coverage",
                    sum(y),
                    "interval",
                    difference(x, y, [groups[k]["cluster"] for k in ids]),
                )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        export(Path(sys.argv[1]))
    check()
