"""Verify the matched screening comparison, including the frozen ligand order."""

import csv
from pathlib import Path
import numpy as np
from .screen_stats import compare


def read(name):
    with Path(__file__).with_name(name).open() as f:
        return list(csv.DictReader(f))


def check():
    rows = read("rigid_screen.csv")
    old = {r["assay"]: r for r in read("retrieval.csv") if r["method"] == "geometric"}
    models = [
        "geometric",
        "energy",
        "contact",
        "both",
        "energy_alone",
        "contact_alone",
        "both_alone",
    ]
    if len(old) != 9 or len(rows) != len(old) * len(models):
        raise ValueError("Incomplete screening panel")
    for model in models:
        subset = [r for r in rows if r["method"] == model]
        if len(subset) != len(old) or {r["assay"] for r in subset} != set(old):
            raise ValueError(model)
        for r in subset:
            b = old[r["assay"]]
            if any(
                r[k] != b[k]
                for k in ("target", "n", "actives", "hits5", "cutoff", "cutoff_0_1")
            ):
                raise ValueError(r["assay"])
            if model == "geometric" and any(
                r[k] != b[k] for k in ("hits", "hits_0_1", "ap", "auroc")
            ):
                raise ValueError("Baseline changed")
            if int(r["hits"]) - int(b["hits"]) != int(r["added"]) - int(r["lost"]):
                raise ValueError("Incorrect hit changes")
        ap = {}
        for r in subset:
            ap.setdefault(r["target"], []).append(float(r["ap"]))
        print(
            model,
            *[
                sum(int(r[k]) for r in subset)
                for k in ("hits_0_1", "hits", "added", "lost")
            ],
            round(np.mean([np.mean(v) for v in ap.values()]), 5),
        )
        if model != "geometric":
            keys, delta, _, ci = compare(rows, model, "geometric")
            print(dict(zip(keys, delta[:, 0].tolist())), ci[:, 0].tolist())


if __name__ == "__main__":
    check()
