"""Recompute the full-panel AlignDockBench summary from the outcome manifest."""

import csv
import math
import statistics
from pathlib import Path


def main():
    path = Path(__file__).with_name("outcomes.csv")
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        flags = reader.fieldnames[6:]
        rows = list(reader)
    assert len(flags) == 20
    assert len(rows) == len({row["case"] for row in rows}) == 369
    assert len({row["template_group"] for row in rows}) == 61
    geometry = joint = failures = 0
    for row in rows:
        success = int(row["status"]) == 0
        rmsd = float(row["rmsd_angstrom"]) if row["rmsd_angstrom"] else math.inf
        geometry += success and 0 <= rmsd < 2
        physical_rmsd = float(row["physical_rmsd_angstrom"]) if row["physical_rmsd_angstrom"] else math.inf
        joint += success and 0 <= rmsd <= 2 and 0 <= physical_rmsd <= 2 and all(row[flag] == "1" for flag in flags)
        failures += not success
    times = [float(row["seconds"]) for row in rows]
    print(f"Geometric top-1: {geometry}/{len(rows)} ({geometry / len(rows):.1%})")
    print(f"Valid top-1: {joint}/{len(rows)} ({joint / len(rows):.1%})")
    print(f"Failed invocations: {failures}")
    print(f"Mean: {statistics.mean(times):.2f} s; median: {statistics.median(times):.2f} s")


if __name__ == "__main__":
    main()
