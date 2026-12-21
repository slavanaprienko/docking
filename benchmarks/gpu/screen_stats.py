"""Paired changes in pooled hits and protein-mean average precision."""

import csv
from pathlib import Path
import numpy as np


def compare(rows, candidate, baseline):
    grouped = {}
    for r in rows:
        if r["panel"] != "full" or r["method"] not in (candidate, baseline):
            continue
        pair = grouped.setdefault((r["target"], r["assay"]), {})
        if r["method"] in pair:
            raise ValueError("Duplicate assay")
        pair[r["method"]] = r
    groups = {}
    for (target, assay), pair in sorted(grouped.items()):
        if len(pair) != 2 or any(
            pair[candidate][k] != pair[baseline][k]
            for k in ("n", "actives", "cutoff", "cutoff_0_1")
        ):
            raise ValueError(f"Unpaired assay {assay}")
        groups.setdefault(target, []).append(
            [
                float(pair[candidate][k]) - float(pair[baseline][k])
                for k in ("hits", "hits_0_1", "ap")
            ]
        )
    if not groups:
        raise ValueError("Empty comparison")
    delta = np.array(
        [
            [a.sum(0)[0], a.sum(0)[1], a.mean(0)[2]]
            for a in map(np.asarray, groups.values())
        ]
    )
    n = len(delta)
    scale = np.array([1, 1, 1 / n])
    ids = np.random.default_rng(711).integers(n, size=(10000, n))
    draws = delta[ids].sum(1) * scale
    return (
        list(groups),
        delta,
        delta.sum(0) * scale,
        np.quantile(draws, [0.025, 0.975], axis=0),
    )


if __name__ == "__main__":
    with Path(__file__).with_name("screen.csv").open() as f:
        rows = list(csv.DictReader(f))
    for model, base in [
        ("net", "new"),
        ("joint", "blend"),
        ("joint", "new"),
        ("joint", "permutation"),
    ]:
        keys, d, point, interval = compare(rows, model, base)
        print(model, base, dict(zip(keys, d[:, 0].tolist())), point, interval)
