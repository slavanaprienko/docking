"""Explore within-case discrimination and model disagreement for width experiments."""

from pathlib import Path
import argparse
import csv
import numpy as np
from .check_width import HERE, METHODS, history
from .check_panel import read


def compute(scores, labels):
    """Return tie-adjusted pair accuracy for this case, or None without pairs."""
    x = np.asarray(scores)
    y = np.asarray(labels)
    if (
        y.dtype.kind != "b"
        or x.shape != y.shape
        or x.ndim != 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a finite score and boolean flag per pose")
    if y.all() or not y.any():
        return None
    margin = x[y][:, None] - x[~y][None, :]
    return float(((margin > 0) + 0.5 * (margin == 0)).mean())


def write(base, root):
    table = []
    for key, labels, scores in history(base, root, raw=True):
        table.append([key, int(labels.sum()), *[compute(s, labels) for s in scores]])
    with (HERE / "width_metrics.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case", "positives", *METHODS])
        w.writerows(table)


def check():
    ref = read(HERE / "contrast_history.csv", "case")
    hits = read(HERE / "width_history.csv", "case")
    d = read(HERE / "width_metrics.csv", "case")
    if ref.keys() != d.keys() or ref.keys() != hits.keys():
        raise ValueError("Unexpected roster")
    for k, r in d.items():
        n = int(r["positives"])
        if not 0 <= n <= 24:
            raise ValueError(k)
        for m in METHODS:
            if 0 < n < 24:
                if not 0 <= float(r[m]) <= 1:
                    raise ValueError(k)
            elif r[m] or int(hits[k][m + "1"]) != int(n > 0):
                raise ValueError(k)
    for p in ("cross", "self"):
        cases = [k for k in ref if k.startswith(p + "-")]
        keys = [k for k in cases if d[k]["base"]]
        print(
            p,
            "informative",
            len(keys),
            "with any hit",
            sum(int(d[k]["positives"]) > 0 for k in cases),
        )
        for m in METHODS:
            pair = np.array([float(d[k][m]) for k in keys])
            print(m, "pair accuracy", round(pair.mean(), 4))
        print(
            "union top 1",
            sum(any(int(hits[k][m + "1"]) for m in METHODS[:3]) for k in cases),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", nargs=2, type=Path)
    args = parser.parse_args()
    if args.history:
        write(*args.history)
    check()
