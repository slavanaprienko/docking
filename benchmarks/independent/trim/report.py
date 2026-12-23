"""Recompute the CPU comparison against the matched local Trim replay."""

import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from check import FLAGS, read_cases

METHODS = ("Trim", "Inlay", "Rosette", "Rosette half", "Rosette quarter")


def load():
    published = ROOT.parent / "outcomes.csv"
    read_cases(published)
    with published.open() as stream:
        groups = {r["case"]: r["group"] for r in csv.DictReader(stream)}
    with (ROOT.parents[1] / "results/external07/posex-cases.csv").open() as stream:
        independent = {r["case"][6:] for r in csv.DictReader(stream)
                       if r["panel"] == "cross" and r["no_pb115"] == "1"}
    keys = sorted(groups)
    data = {method: {} for method in METHODS}
    with (ROOT / "poses.csv").open() as stream:
        for row in csv.DictReader(stream):
            key, method = row["case"], row["method"]
            if key not in groups or method not in data or key in data[method]:
                raise ValueError((method, key))
            flags = [row[name] for name in FLAGS]
            distance = float(row["rmsd_angstrom"])
            if not set(flags) <= {"0", "1"} or not np.isfinite(distance) or distance < 0:
                raise ValueError((method, key))
            data[method][key] = int(distance <= 2 and all(v == "1" for v in flags))
    if any(set(rows) != set(groups) for rows in data.values()):
        raise ValueError("Missing prediction")
    index = np.unique([groups[k] for k in keys], return_inverse=True)[1]
    subset = np.array([k in independent for k in keys])
    if subset.sum() != 176:
        raise ValueError("Earlier-study subset changed")
    return {m: np.array([v[k] for k in keys]) for m, v in data.items()}, index, subset


def main():
    results, index, subset = load()
    n = len(np.unique(index))
    samples = np.random.default_rng(17).integers(0, n, size=(20000, n))
    sizes = np.bincount(index)[samples].sum(axis=1)
    print("Method | Hits/463 | Gained | Lost | Hits/176 | 95% interval in points")
    for method, hits in results.items():
        change = hits - results["Trim"]
        resampled = np.bincount(index, weights=change)[samples].sum(axis=1)
        bounds = np.percentile(100 * resampled / sizes, [2.5, 97.5])
        print(method, hits.sum(), (change > 0).sum(), (change < 0).sum(),
              hits[subset].sum(), np.round(bounds, 1), sep=" | ")


if __name__ == "__main__":
    main()
