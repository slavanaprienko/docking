"""Publish paired validation counts without distributing molecules or case identifiers.

Each protein group gives the eight outcomes for a three-way comparison.
Bit order is Rill, Flint, Canopy. A one denotes valid top-1 recovery at 2 Å.
"""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
from pathlib import Path

from .runner import MODELS

BITS = tuple("".join(b) for b in product("01", repeat=len(MODELS)))
ONE = tuple(m + "_1A" for m in MODELS)
FIELDS = ("task", "group", "cases", *BITS, *ONE)


def tabulate(roster, hits, strict):
    if set(hits) != set(MODELS) or set(strict) != set(MODELS):
        raise ValueError("Need the three frozen methods")
    for m in MODELS:
        if set(roster) != set(hits[m]) or set(roster) != set(strict[m]):
            raise ValueError("Methods have different rosters")
    by_group = defaultdict(Counter)
    for i, row in roster.items():
        task = row["task"]
        if task not in {"cross", "redock"}:
            raise ValueError("Unknown task")
        counts = by_group[task, row["group"]]
        values = [int(hits[m][i]) for m in MODELS]
        if any(v not in (0, 1) for v in values):
            raise ValueError("Expected zero or one")
        counts["".join(map(str, values))] += 1
        counts["cases"] += 1
        for m, flag, label in zip(MODELS, values, ONE, strict=True):
            small = int(strict[m][i])
            if not 0 <= small <= flag:
                raise ValueError("Every 1 Å recovery is also a 2 Å recovery")
            counts[label] += small
    serial = Counter()
    for (task, _), counts in sorted(by_group.items()):
        serial[task] += 1
        yield [task, serial[task], *(counts[k] for k in FIELDS[2:])]


def write_groups(runs, output):
    # Data host only. Depend on the official implementation for all outcome calls.
    from docking_benchmarks.headwaters.bundle import read_role
    from docking_benchmarks.headwaters.common import FROZEN, index, table
    from docking_benchmarks.headwaters.compare import validation

    roster = index(read_role(FROZEN, "validation"), "id")
    hits, strict = {}, {}
    for m in MODELS:
        root = runs / m / "scores"
        hits[m] = validation(FROZEN, root, roster)
        strict[m] = {
            row["id"]: int(row["valid_1A"] == "True")
            for row in table(root / "validation.csv")
        }
    rows = list(tabulate(roster, hits, strict))
    with output.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write_groups(a.runs, a.out)
