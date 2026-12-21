"""Paired flexible versus rigid ranking on the same nine AVE assays."""

import numpy as np
from .check_rigid_screen import read
from .screen_stats import compare


def check():
    rigid = read("rigid_screen.csv")
    flex = read("flex_screen.csv")
    base = {(r["assay"], r["method"]): r for r in rigid}
    if (
        len(base) != 63
        or len(flex) != 63
        or set(base) != {(r["assay"], r["method"]) for r in flex}
    ):
        raise ValueError("Incomplete comparison")
    for r in flex:
        ref = base[r["assay"], r["method"]]
        if any(
            ref[k] != r[k]
            for k in (
                "target",
                "panel",
                "n",
                "cutoff",
                "cutoff_0_1",
                "actives",
                "hits5",
            )
        ):
            raise ValueError("Unmatched assay")
        if int(r["hits"]) - int(ref["hits"]) != int(r["added"]) - int(r["lost"]):
            raise ValueError("Unpaired hits")
        if r["method"] == "geometric" and r != ref:
            raise ValueError("Changed ligand ranking")
    for method in dict.fromkeys(r["method"] for r in flex):
        rows = [r for r in flex if r["method"] == method]
        paired = rows + [
            dict(r, method="rigid") for r in rigid if r["method"] == method
        ]
        keys, d, _, interval = compare(paired, method, "rigid")
        ap = {}
        for r in rows:
            ap.setdefault(r["target"], []).append(float(r["ap"]))
        print(
            method,
            *[
                sum(int(r[k]) for r in rows)
                for k in ("hits_0_1", "hits", "added", "lost")
            ],
            round(np.mean([np.mean(v) for v in ap.values()]), 5),
            interval[:, 0].tolist(),
        )
        if method in ("energy", "contact", "both"):
            print(dict(zip(keys, d[:, 0].tolist())))
            print("vs ligand", compare(flex, method, "geometric")[3][:, 0].tolist())


if __name__ == "__main__":
    check()
