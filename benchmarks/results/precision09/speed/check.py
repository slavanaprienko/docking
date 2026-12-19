"""Recalculate the paired CLI speed ratios and check archive equivalence.

Run from any directory with Python 3.11+ and NumPy.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def receipt(table, report):
    data = HERE / table
    summary = json.loads((HERE / report).read_text(encoding="utf-8"))
    check(hashlib.sha256(data.read_bytes()).hexdigest() == summary["csv_sha256"], table)
    with data.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream)), summary


def check_archives():
    rows, doc = receipt("archive-parity.csv", "archive-parity-summary.json")
    check([int(r["slot"]) for r in rows] == list(range(1, 121)), "Archive roster")
    bands = Counter()
    for row in rows:
        status = row["public080_status"]
        ref = row["public080_fdarch1_sha256"]
        check(status in ("ok", "unsupported_input"), "Archive status")
        ok = status == "ok"
        check((len(ref) == 64 and int(ref, 16) >= 0) if ok else not ref, "Archive digest")
        for arm in ("native09", "portable09"):
            check(row[arm + "_status"] == status and row[arm + "_fdarch1_sha256"] == ref, arm)
            check(row[arm + "_matches_public080"] == ("1" if ok else ""), arm)
        bands[row["ligand_size_band"], status] += 1
    for size, eligible in [("small", 37), ("medium", 40), ("large", 38)]:
        check(bands[size, "ok"] == eligible and bands[size, "unsupported_input"] == 40 - eligible, size)
    for tag in ("native09", "portable09"):
        check(doc["exact_archive_matches_against_public080"][tag] == 115, tag)
    print("Both archive builds reproduced 115 eligible outputs. Five unsupported inputs remained in the roster.")
    return doc["archive_executable_sha256"]


def check_interval(values, summary, draws, seed):
    values = np.asarray(values, dtype=float)
    check(values.shape == (8, 2) and (values > 0).all(), "Receptor totals")
    indices = np.random.default_rng(seed).integers(8, size=(draws, 8))
    totals = values[indices].sum(axis=1)
    log = np.log(values[:, 0] / values[:, 1])
    estimates = {
        "ratio": values[:, 0].sum() / values[:, 1].sum(),
        "ci95": np.quantile(totals[:, 0] / totals[:, 1], [.025, .975]),
        "equal_receptor_ratio": np.exp(log.mean()),
        "equal_receptor_ci95": np.quantile(np.exp(log[indices].mean(axis=1)), [.025, .975]),
    }
    for name, value in estimates.items():
        check(np.allclose(value, summary[name], atol=1e-10, rtol=1e-10), name)
    return estimates["ratio"]


def check_cli(archives):
    rows, doc = receipt("paired-cli.csv", "paired-summary.json")
    check([int(r["sequence"]) for r in rows] == list(range(1, 129)), "CLI roster")
    check(doc["qualified"] and doc["bootstrap_seed"] == 6206 and doc["bootstrap_draws"] == 10_000, "Protocol")
    for tag, arm in [("v08", "public080"), ("v09", "portable09")]:
        check(doc["binaries"][tag]["archive_sha256"] == archives[arm], arm)
    groups = defaultdict(list)
    repeats = defaultdict(list)
    for row in rows:
        key = row["mode"] + "-" + row["threads"] + "t"
        check(key in ("batch-1t", "batch-4t", "single-1t", "single-4t"), key)
        check(row["exact"] == "1" and row["v08_output_sha256"] == row["v09_output_sha256"], "CLI parity")
        check(len(row["v08_output_sha256"]) == 64 and row["repeat"] in ("1", "2"), "Output")
        n = 3 if row["mode"] == "batch" else 1
        check(int(row["v08_docked"]) == int(row["v09_docked"]) == n, "CLI count")
        slots = sorted(row["queries"].split("-"))
        check((slots == ["1", "2", "3"]) if n == 3 else (len(slots) == 1 and slots[0] in ("1", "2", "3")), "Queries")
        repeats[key, row["receptor"], tuple(slots)].append(row)
        groups[key].append(row)
    check(len(repeats) == 64 and len(groups) == 4, "CLI workload")
    for pair in repeats.values():
        check(sorted(r["repeat"] for r in pair) == ["1", "2"], "Repetitions")
        check(sorted(r["first"] for r in pair) == ["v08", "v09"], "Order")
        check(pair[0]["v08_output_sha256"] == pair[1]["v08_output_sha256"], "Repeat parity")
    for key, subset in sorted(groups.items()):
        report = doc["workloads"][key]
        check(report["pairs"] == report["exact_pairs"] == len(subset), key)
        wall, cpu, common = [], [], []
        for group in range(1, 9):
            sample = [r for r in subset if int(r["receptor"]) == group]
            check(len(sample) == (2 if key.startswith("batch") else 6), "Receptor workload")
            common.append([sum(int(r["common_ns"]) for r in sample) / 1e9])
            wall.append([sum(int(r[v + "_wall_ns"]) for r in sample) / 1e9 for v in ("v08", "v09")])
            cpu.append([sum(float(r[v + "_user_s"]) + float(r[v + "_system_s"]) for r in sample)
                        for v in ("v08", "v09")])
        stats = report["all_intended"]
        ratios = [check_interval(values, stats[which], 10_000, 6206) for values, which in (
            (wall, "wall_speedup"), (cpu, "cpu_speedup"),
            (np.asarray(wall) + common, "staging_inclusive_wall_speedup"))]
        print(f"{key}  {len(subset)} matched commands  wall {ratios[0]:.3f}x  CPU {ratios[1]:.3f}x")


def check_precision():
    rows, doc = receipt("precision-timing.csv", "precision-timing-summary.json")
    check(len(rows) == 128, "Precision roster")
    parity = doc["pose_and_identity_against_single_1t"]
    check(len(parity) == 8, "Missing parity comparison")
    for label, result in parity.items():
        check(result["identity_exact"] == result["pose_exact"] == result["compared"] == 24, label)
        check(not result["mismatches"] and not result["unavailable"], label)
    paired = json.loads((HERE / "paired-summary.json").read_text(encoding="utf-8"))
    for kind in ("archive", "library"):
        check(paired["binaries"]["v09"][kind + "_sha256"] == doc["executables_sha256"][kind], kind)
    groups = defaultdict(list)
    matched = defaultdict(list)
    for row in rows:
        tier = row["mode"] + "_" + row["threads"] + "t"
        method = row["method"]
        check(method in ("precision", "both"), method)
        check(int(row["ligands"]) == (1 if row["mode"] == "single" else 3), "Ligand count")
        check(float(row["wall_s"]) > 0 and float(row["cpu_s"]) > 0, "Nonpositive time")
        check(math.isclose(float(row["user_s"]) + float(row["system_s"]), float(row["cpu_s"]),
                           abs_tol=0.000003), "CPU sum")
        check(row["status"] == "ok" and int(row["docked"]) == int(row["ligands"]) and
              int(row["fallbacks"]) == 0, "Unexpected precision command outcome")
        groups[tier, method].append(row)
        matched[tier, row["group"], row["slots"]].append(row)
    check(len(groups) == 8 and len(matched) == 64, "Precision workloads")
    for pair in matched.values():
        check(sorted(r["method"] for r in pair) == ["both", "precision"], "Precision pair")
        check(sorted(r["paired_order"] for r in pair) == ["1", "2"], "Pair order")
    for (tier, method), rows in sorted(groups.items()):
        totals = doc["comparisons"][tier][method]
        check(len(rows) == (24 if tier.startswith("single") else 8), tier)
        check(sum(int(r["ligands"]) for r in rows) == totals["intended"] == 24, tier)
        for field in ("docked", "fallbacks"):
            check(sum(int(r[field]) for r in rows) == totals[field], field)
        for field in ("wall_s", "cpu_s"):
            check(math.isclose(sum(float(r[field]) for r in rows), totals[field], abs_tol=0.00003), field)
        print(f"{tier}  {method}  24 ligands  wall {totals['wall_s']:.3f}s  CPU {totals['cpu_s']:.3f}s")


if __name__ == "__main__":
    check_cli(check_archives())
    check_precision()
