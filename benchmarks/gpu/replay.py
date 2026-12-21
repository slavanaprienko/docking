"""Audit frozen Contest selections using released, per-pose PB26 and RMSD."""

import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("assisted_adjusted", "cold_adjusted")


def read_table(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Duplicate case")
    return {r["id"]: r for r in rows}


def audit(rows, choices, arm):
    y = []
    for key, r in rows.items():
        chosen = choices[key]
        fields = [chosen[arm + s] for s in ("", "_mean")]
        if r[arm + "_status"] == "shared_preparation_failed":
            if any(fields):
                raise ValueError(key)
            y.append([0] * 4)
            continue
        ids = r[arm + "_candidate_ids"].split()
        rms = np.asarray(r[arm + "_rmsd_A"].split(), dtype=float)
        flags = r[arm + "_pb26_by_rank"]
        if (
            len(set(ids)) != 9
            or len(ids) != 9
            or len(rms) != 9
            or len(flags) != 9
            or set(flags) - set("01")
            or not np.isfinite(rms).all()
        ):
            raise ValueError(key)
        hits = (rms < 2) & np.array([v == "1" for v in flags])
        if hits[0] != int(r[arm + "_joint_first"]) or hits.any() != int(
            r[arm + "_joint_nine"]
        ):
            raise ValueError(key)
        y.append([hits[0], *(hits[ids.index(v)] for v in fields), hits.any()])
    y = np.array(y, dtype=int)
    d = y[:, 1] - y[:, 0]
    groups, g = np.unique(
        [r["dependency_cluster"] for r in rows.values()], return_inverse=True
    )
    num = np.bincount(g)
    sel = np.random.default_rng(777).integers(len(groups), size=(10000, len(groups)))
    diff = np.bincount(g, weights=d)
    ci = np.quantile(diff[sel].sum(1) / num[sel].sum(1), [0.025, 0.975])
    return (
        y.sum(0).tolist(),
        int(sum(d == 1)),
        int(sum(d == -1)),
        np.round(100 * ci, 2).tolist(),
    )


if __name__ == "__main__":
    rows = read_table(HERE.parent / "results/precision09/paired_cases.csv")
    choices = read_table(HERE / "selections.csv")
    if rows.keys() != choices.keys() or len(rows) != 860:
        raise ValueError("Unexpected roster")
    for panel in ["cross", "self"]:
        data = {k: r for k, r in rows.items() if r["panel"] == panel}
        for arm in ARMS:
            print(panel, arm, audit(data, choices, arm))
