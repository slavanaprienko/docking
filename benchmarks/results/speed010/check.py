"""Recompute Astex accuracy and paired wall times using the Python standard library."""

import csv
from math import isfinite
from pathlib import Path
from statistics import median

engines = ("fixed", "vina", "qvina")
cases = {}
with Path(__file__).with_name("astex.csv").open() as stream:
    for row in csv.DictReader(stream):
        key = row["entry"]
        name = row["engine"]
        seconds = float(row["seconds"])
        poses = list(map(float, row["rmsd"].split()))
        if not isfinite(seconds) or seconds <= 0 or len(poses) > 9:
            raise ValueError(row)
        if any(not isfinite(d) or d < 0 for d in poses):
            raise ValueError(row)
        case = cases.setdefault(key, {})
        if name in case or bool(poses) != (row["status"] == "ok"):
            raise ValueError(row)
        case[name] = seconds, poses

if len(cases) != 41 or any(set(c) != set(engines) for c in cases.values()):
    raise ValueError("Incomplete panel")
paired = [c for c in cases.values() if all(c[n][1] for n in engines)]
print("Shared timings", len(paired))
for name in engines:
    times = [c[name][0] for c in paired]
    print(
        name,
        "seconds total / median",
        round(sum(times), 3),
        round(median(times), 4),
        "time relative to Fixed Dock",
        round(sum(times) / sum(c["fixed"][0] for c in paired), 2),
    )
    for subset in (cases.values(), paired):
        print(
            "cases / first / nine",
            len(subset),
            *(sum(any(d < 2 for d in c[name][1][:k]) for c in subset) for k in (1, 9)),
        )
