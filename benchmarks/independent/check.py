"""Recompute recovery and paired group intervals from the public case records."""

import csv
import hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent


def read_cases(path):
    table = defaultdict(dict)
    groups = {}
    backend = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            k, m = r["case"], r["engine"]
            if k in table[m] or not k or not m:
                raise ValueError("Duplicate or unnamed record")
            if not r["group"] or groups.setdefault(k, r["group"]) != r["group"]:
                raise ValueError(k)
            if (
                r["backend"] not in {"CPU", "GPU"}
                or backend.setdefault(m, r["backend"]) != r["backend"]
            ):
                raise ValueError(m)
            x, y = int(r["before"]), int(r["after"])
            fail = r["failure"]
            if (
                x not in (0, 1)
                or y not in (0, 1)
                or fail not in ("", "relaxation", "docking")
            ):
                raise ValueError(r)
            if (fail and y) or (fail == "docking" and x):
                raise ValueError(r)
            table[m][k] = (x, y, int(fail == "docking"), int(fail == "relaxation"))
    if (
        len(groups) != 463
        or len(set(groups.values())) != 38
        or len({k[:4] for k in groups}) != 128
    ):
        raise ValueError("Panel changed")
    if set(backend) != {
        "Mooring",
        "Trim",
        "SurfDock",
        "GNINA",
        "AutoDock Vina",
        "QuickVina 2",
        "smina",
        "Uni-Dock",
        "Vina-GPU 2.1",
        "AutoDock-GPU",
        "Uni-Dock 2",
    }:
        raise ValueError("Engine roster changed")
    for m, rows in table.items():
        if rows.keys() != groups.keys():
            raise ValueError("Incomplete panel for " + m)
    cpu = {"Trim", "AutoDock Vina", "QuickVina 2", "smina"}
    if {m for m, device in backend.items() if device == "CPU"} != cpu:
        raise ValueError("Incorrect engine backend")
    keys = sorted(groups)
    roster = "".join(f"{k},{groups[k]}\n" for k in keys)
    expected = "15433f72171ed60562a241f9aff90603acdc29c5dcce0feb7bd6988fa5e36f4a"
    if hashlib.sha256(roster.encode()).hexdigest() != expected:
        raise ValueError("Case IDs or receptor groups changed")
    arrays = {m: np.array([rows[k] for k in keys]) for m, rows in table.items()}
    return backend, arrays, np.unique([groups[k] for k in keys], return_inverse=True)[1]


def report(path=ROOT / "outcomes.csv"):
    backend, arrays, index = read_cases(path)
    replicates = np.random.default_rng(17).integers(0, 38, size=(20000, 38))
    n = np.bincount(index)[replicates].sum(axis=1)
    for device, ours in [("GPU", "Mooring"), ("CPU", "Trim")]:
        print(
            device,
            "first-pose hits before and after, docking misses, relaxation failures",
        )
        for name in sorted(
            (m for m in arrays if backend[m] == device),
            key=lambda m: -arrays[m][:, 1].sum(),
        ):
            data = arrays[name]
            print(name, *data.sum(axis=0))
            if name == ours:
                continue
            for i, stage in enumerate(("before", "after")):
                d = arrays[ours][:, i] - data[:, i]
                effect = np.bincount(index, weights=d)[replicates].sum(axis=1) / n
                interval = np.round(np.percentile(100 * effect, [2.5, 97.5]), 1)
                print(
                    f"  {stage} {ours} minus {name} {d.sum()} hits, 95% interval {interval} points"
                )


if __name__ == "__main__":
    report()
