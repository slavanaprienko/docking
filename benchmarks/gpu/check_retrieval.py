"""Verify the screening prefix comparison and estimate protein-level uncertainty."""

import csv
from pathlib import Path
import numpy as np
from .screen_stats import compare

HERE = Path(__file__).parent


def check():
    with (HERE / "retrieval.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (HERE / "screen.csv").open() as f:
        baseline = {
            (r["assay"], r["method"]): r
            for r in csv.DictReader(f)
            if r["panel"] == "full" and r["method"] in ("new", "ligand", "net", "blend")
        }
    assays = {k[0] for k in baseline}
    methods = {
        "new",
        "net",
        "ligand",
        "blend",
        "geometric",
        "reciprocal",
        "arithmetic",
        "kernel",
        "cosine",
        "nearest",
        "kernel_blend",
        "cosine_blend",
        "nearest_blend",
    }
    indexed = {(r["assay"], r["method"]): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != {
        (a, m) for a in assays for m in methods
    }:
        raise ValueError("Incomplete panel")
    for key, r in indexed.items():
        if key in baseline and any(r[k] != v for k, v in baseline[key].items()):
            raise ValueError("Archived result mismatch")
        old = indexed[r["assay"], "new"]
        hits, small, large, added, lost, outside = [
            int(r[k]) for k in ("hits", "hits_0_1", "hits5", "added", "lost", "outside")
        ]
        if (
            not 0 <= small <= hits <= large <= int(r["actives"])
            or not 0 <= outside <= hits
            or not 0 <= added <= hits
            or not 0 <= lost <= int(old["hits"])
            or hits != int(old["hits"]) + added - lost
            or large > (int(r["n"]) + 19) // 20
        ):
            raise ValueError("Inconsistent prefix count")
    for m in sorted(methods):
        sub = [r for r in rows if r["method"] == m]
        ap = np.mean(
            [
                np.mean([float(r["ap"]) for r in sub if r["target"] == p])
                for p in sorted({r["target"] for r in sub})
            ]
        )
        print(
            m,
            *[
                sum(int(r[k]) for r in sub)
                for k in ("hits_0_1", "hits", "hits5", "outside")
            ],
            round(ap, 5),
        )
    for m, b, metric in [
        ("kernel_blend", "new", "hits"),
        ("geometric", "net", "hits5"),
        ("geometric", "new", "hits"),
        ("geometric", "new", "hits5"),
        ("geometric", "ligand", "hits5"),
    ]:
        swapped = [dict(r, hits=r[metric]) for r in rows]
        keys, d, delta, ci = compare(swapped, m, b)
        print(
            m,
            b,
            metric,
            delta[0],
            ci[:, 0],
            dict(zip(keys, d[:, 0].astype(int).tolist())),
        )


if __name__ == "__main__":
    check()
