"""Replay the interface model, its blend, and single rigid step."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from .check_panel import HERE, read, difference


def collect(folder):
    rows = []
    for k, r in read(HERE / "partial.csv", "case").items():
        if not r["flags"]:
            rows.append([k, *([0] * 6), "", ""])
            continue
        with np.load(folder / "updates" / (k + ".npz")) as z:
            orders = z["orders"]
        if orders.shape != (3, 27) or not np.all(
            np.sort(orders, axis=1) == np.arange(27)
        ):
            raise ValueError("Invalid ranking")
        flags = [
            int(any(r["flags"][i] == "1" for i in order[:n]))
            for order in orders
            for n in (1, 9)
        ]
        ((d, valid, _),) = json.loads((folder / "audits" / (k + ".json")).read_text())
        if not np.isfinite(d) or d < 2 and valid is None:
            raise ValueError("Invalid rigid audit")
        rows.append([k, *flags, d, int(valid) if valid is not None else ""])
    with (HERE / "interface_extension.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "case",
                "base1",
                "base9",
                "verify1",
                "verify9",
                "blend1",
                "blend9",
                "step_rms",
                "step_valid",
            ]
        )
        writer.writerows(rows)


def check():
    for study in ("history", "extension"):
        history = study == "history"
        data = read(HERE / f"interface_{study}.csv", "case")
        refs = read(
            HERE / ("contrast_history.csv" if history else "contrast_replay.csv"),
            "case",
        )
        cases = refs if history else read(HERE / "extension_paired.csv", "case")
        if data.keys() != cases.keys():
            raise ValueError("Missing cases")
        for k, r in data.items():
            for m in ("base", "verify", "blend"):
                if not 0 <= int(r[m + "1"]) <= int(r[m + "9"]) <= 1:
                    raise ValueError(k)
            for n in ("1", "9"):
                if r["base" + n] != refs[k][("network" if history else "mix") + n]:
                    raise ValueError(k)
            if not history:
                if bool(r["step_rms"]) != bool(int(cases[k]["prepared"])):
                    raise ValueError(k)
                d = float(r["step_rms"] or "inf")
                if d < 2 and r["step_valid"] not in ("0", "1"):
                    raise ValueError(k)
                r["step1"] = int(d < 2 and r["step_valid"] == "1")
        for panel in ("cross", "self"):
            ids = [k for k in data if k.startswith(panel + "-")]
            groups = [refs[k]["accession" if history else "cluster"] for k in ids]
            print(study, panel, len(ids))
            for n in ("1", "9"):
                comparisons = [("verify", "base"), ("blend", "base")]
                if not history and n == "1":
                    comparisons += [("step", "blend"), ("step", "base")]
                for a, b in comparisons:
                    x, y = [
                        np.array([int(data[k][m + n]) for k in ids]) for m in (a, b)
                    ]
                    print(
                        n,
                        a,
                        b,
                        sum(x),
                        sum(y),
                        sum(x > y),
                        sum(x < y),
                        difference(x, y, groups),
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    args = p.parse_args()
    if args.collect:
        collect(args.collect)
    check()
