"""Compare each preset with default docking by resampling intact complexes."""

import csv
from pathlib import Path

import numpy as np


def compare(rows, offset, profile, endpoint):
    paired = {}
    for row in rows:
        if row["offset"] != offset or row["profile"] not in ("base", profile):
            continue
        key = row["entry"], row["seed"], row["profile"]
        if key in paired:
            raise ValueError(f"Duplicate measurement {key}")
        paired[key] = int(row[endpoint])
    entries = sorted({entry for entry, _, _ in paired})
    delta = np.array([
        sum(paired[entry, seed, profile] - paired[entry, seed, "base"] for seed in ("1", "2", "3")) / 3
        for entry in entries
    ])
    draws = np.random.default_rng(303).choice(delta, (10000, len(entries))).mean(axis=1)
    low, high = 100 * np.quantile(draws, [0.025, 0.975])
    return (offset, endpoint, profile, (delta > 0).sum(), (delta < 0).sum(), (delta == 0).sum(),
            round(100 * delta.mean(), 1), round(low, 1), round(high, 1))


if __name__ == "__main__":
    with Path(__file__).with_name("geometry.csv").open() as data:
        rows = list(csv.DictReader(data))
    print("offset endpoint profile improved worsened tied gain_pp lower_pp upper_pp")
    for offset in ("0", "3"):
        for profile in ("thorough_fitted", "iterative_fitted"):
            for endpoint in ("top1", "top9"):
                print(*compare(rows, offset, profile, endpoint))
