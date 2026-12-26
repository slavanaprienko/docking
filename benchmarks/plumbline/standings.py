"""Recompute the box-only standings from audited first poses and measured times."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import fmean
import sys

from benchmarks.box.report import outcomes, registration
from benchmarks.pareto.study import read, require
from benchmarks.trim.ledger import load_controls
from .compare import CONTROLS
from .ledger import check, paths
from .timing import stats

HERE = Path(__file__).parent
FAMILIES = ("Astex", "PoseX-CD", "Wierbowski", "Tide", "PoseBusters")


def count_failures(filename):
    """How many geometrically correct poses fail just the internal energy test?"""
    failed = defaultdict(int)
    with gzip.open(filename, "rt", newline="") as f:
        for row in csv.DictReader(f):
            if row["rank"] != "1" or row["near"] != "1" or row["hit"] == "1":
                continue
            if row["checks"] == "1" * 13 + "0" + "1" * 6:
                failed[row["method"]] += 1
    return failed


def record(cases, decisions, method, times, processor, coefficients, settings):
    groups = defaultdict(list)
    hits = defaultdict(int)
    for key, case in cases.items():
        hit = decisions[key].hit
        groups[case.family, case.group].append(hit)
        hits[case.family] += hit
        if case.site in {"independent", "occupied"}:
            hits["independent"] += hit
    total = sum(r.hit for r in decisions.values())
    near = sum(r.near for r in decisions.values())
    require(times["n"] == 2766 and len(decisions) == 2772, "Different populations")
    return {
        "method": method,
        "valid": total,
        "percent": round(100.0 * total / len(decisions), 2),
        "near": near,
        "invalid_near": near - total,
        "cross_docking": total - hits["PoseBusters"],
        "independent": hits["independent"],
        **{label: hits[label] for label in FAMILIES},
        "group_percent": round(100.0 * fmean(map(fmean, groups.values())), 2),
        "mean_s": times["mean"],
        "median_s": times["median"],
        "p95_s": times["p95"],
        "processor": processor,
        "coefficients": coefficients,
        "settings": settings,
    }


def table(prefixes, weights):
    cases = registration()
    controls = load_controls(read(CONTROLS), cases)
    common = [
        k for k in cases if all(r[k].seconds is not None for r in controls.values())
    ]
    out = []
    for name, values in controls.items():
        times = stats(values[k].seconds for k in common)
        out.append(record(cases, values, name, times, "AMD EPYC 9575F", "", ""))
    expected = None
    for prefix in prefixes:
        verified = check(prefix, weights)
        meta, file, _ = paths(prefix)
        run = json.loads(meta.read_bytes())
        if expected is None:
            expected = run["panels"]
        require(run["panels"] == expected, "Cannot combine different inputs")
        methods = outcomes([file], cases)
        strain = count_failures(file)
        for name, values in methods.items():
            config = run["protocols"][name]
            total = config["total_parameters"]
            fitted = config["coefficients"] + config["forces"]
            row = record(
                cases,
                values,
                name,
                verified[name]["wall"],
                config["processor"],
                fitted,
                total - fitted,
            )
            row["strain_only"] = strain[name]
            out.append(row)
    require(len(set(r["method"] for r in out)) == len(out), "Repeated run")
    return sorted(out, key=lambda r: (-r["valid"], r["mean_s"]))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("prefixes", nargs="+", type=Path)
    p.add_argument("--weights", type=Path, default=HERE / "weights")
    args = p.parse_args()
    rows = table(args.prefixes, args.weights)
    output = csv.DictWriter(
        sys.stdout,
        [*dict.fromkeys(k for row in rows for k in row)],
        lineterminator="\n",
    )
    output.writeheader()
    for row in rows:
        for k in ("mean_s", "median_s", "p95_s"):
            row[k] = round(row[k], 3)
        output.writerow(row)
