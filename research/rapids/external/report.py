"""Compare one sealed Jade prediction per historical case to the matched CPU study."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

from docking_benchmarks.case import LABELS
from docking_benchmarks.cpu.launch import METHODS
from docking_benchmarks.leaderboard.matched import published
from docking_benchmarks.leaderboard.model import Leaderboard, cluster_interval
from docking_benchmarks.leaderboard.panel import read_scores
from research.tributary.kit import sha, load
from . import pack, stats, submission


def times(values):
    return dict(
        n=len(values), mean=round(mean(values), 6), median=round(median(values), 6)
    )


def report(directory):
    order, calls, proof = submission.checked(directory / "staged", directory / "bench")
    receipt = load(directory / "seal.json")
    if dict(sealed=receipt["sealed"], **proof) != receipt:
        raise ValueError("External submission changed")
    measurements = defaultdict(dict)
    for (panel, name), r in zip(order, calls, strict=True):
        measurements[panel][name] = r
    board = published(Leaderboard())
    idx = {k: c for c in board.cohorts.values() for k in c.cases}
    if tuple(LABELS[k] for k in stats.METHODS[1:]) != stats.LABELS[1:]:
        raise ValueError("External program label mismatch")
    result = {}
    for panel, n in pack.SIZES.items():
        saved = board.root / f"results/matched/{panel}.csv"
        fresh = directory / f"scores/{panel}.csv"
        baseline = read_scores(board, panel, saved, METHODS)
        current = read_scores(board, panel, fresh, ["jade"])
        rows = measurements[panel]
        if (
            len(rows) != n
            or rows.keys() != current["jade"].keys()
            or any(
                (r["status"] != "ok") != (current["jade"][i].failure == "docking")
                for i, r in rows.items()
            )
        ):
            raise ValueError("Attempt log and scoring table differ")
        groups = {k: idx[k].cases[k].group for k in rows}
        combined = dict(**current, **baseline)
        paired = stats.rows(combined, groups)
        data = stats.inspect(paired)
        # Compare our vectorized resampling with the public implementation.
        diffs = Counter()
        for k, g in groups.items():
            diffs[g] += int(combined["jade"][k].valid) - int(
                combined["ensemble"][k].valid
            )
        ref = cluster_interval(Counter(groups.values()), diffs)
        if not ref or stats.rounded(x / 100 for x in ref) != [
            data["delta"][1],
            *data["delta_interval"][1],
        ]:
            raise ValueError("Mismatched paired cluster interval")
        common = [
            i for i in rows if all(baseline[k][i].seconds is not None for k in METHODS)
        ]
        timing = [times([rows[i]["seconds"] for i in common])]
        for method in stats.METHODS[1:]:
            timing.append(times([combined[method][i].seconds for i in common]))
        result[panel] = dict(
            **data,
            score_sha256=sha(fresh),
            baseline_sha256=sha(saved),
            timing_common=timing,
            jade_all=times([r["seconds"] for r in rows.values()]),
            calls=dict(Counter(r["status"] for r in rows.values())),
            site_counts=dict(Counter(idx[k].cases[k].site for k in rows)),
        )
        print(
            panel,
            n,
            data["hits"],
            data["delta_interval"][1],
            "failures",
            data["failures"],
        )
    root = Path(__file__).parents[1]
    return dict(
        freeze=sha(root / "evidence/freeze.json"),
        archive=load(root / "evidence/freeze.json")["archive_sha256"],
        scripts={
            name: sha(root / "external" / name)
            for name in (
                "pack.py",
                "infer.py",
                "submission.py",
                "judge.sh",
                "report.py",
                "stats.py",
            )
        },
        benchmark="headwaters-v1.0.0",
        submission=receipt,
        methods=stats.METHODS,
        labels=stats.LABELS,
        group_fields=[
            "valid_2A",
            "valid_1A",
            "geometric_2A",
            "failed_command_or_score",
            "also_recovered_by_jade",
        ],
        bootstrap=dict(draws=10000, seed=17, unit="registered_group"),
        panels=result,
    )


def save(path, obj):
    """One row per group keeps the paired counts readable in a text diff."""

    def encode(value, depth=0):
        if isinstance(value, dict):
            rows = [
                json.dumps(k) + ": " + encode(v, depth + 1)
                for k, v in sorted(value.items())
            ]
            left, right = "{", "}"
        elif isinstance(value, list) and value and isinstance(value[0], (list, dict)):
            rows = [json.dumps(v, sort_keys=True, allow_nan=False) for v in value]
            left, right = "[", "]"
        else:
            return json.dumps(value, allow_nan=False)
        newline = "\n" + "  " * depth
        joined = ("," + newline + "  ").join(rows)
        return left + newline + "  " + joined + newline + right

    text = encode(obj)
    if json.loads(text) != json.loads(json.dumps(obj)):
        raise ValueError("External report serialization mismatch")
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, report(a.work))
