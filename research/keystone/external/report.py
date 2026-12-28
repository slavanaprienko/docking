"""Reconstruct the sealed external comparison on the scoring host or custodian."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from docking_benchmarks.case import LABELS
from docking_benchmarks.cpu.launch import METHODS
from docking_benchmarks.leaderboard.matched import published
from docking_benchmarks.leaderboard.model import Leaderboard, cluster_interval
from docking_benchmarks.leaderboard.panel import read_scores
from research.rapids.external import pack, submission
from research.rapids.external.report import times, save
from research.tributary.kit import sha, load
from . import stats

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT.parent / "rapids"


def inspect_seal(directory):
    order, calls, proof = submission.checked(directory / "staged", directory / "bench")
    receipt = load(directory / "seal.json")
    if dict(sealed=receipt["sealed"], **proof) != receipt:
        raise ValueError("External submission changed")
    measurements = defaultdict(dict)
    for (panel, name), r in zip(order, calls, strict=True):
        measurements[panel][name] = r
    return proof, receipt, measurements


def cross_check(combined, groups, index, results):
    """Compare both estimands with the benchmark project's independent implementation."""
    diffs = Counter()
    k = stats.METHODS[index]
    for i, g in groups.items():
        diffs[g] += int(combined["truss"][i].valid) - int(combined[k][i].valid)
    for equal, key in ((False, "delta"), (True, "delta_macro")):
        ref = cluster_interval(Counter(groups.values()), diffs, equal_groups=equal)
        if not ref or stats.rounded(x / 100 for x in ref) != [
            results[key][index],
            *results[key + "_interval"][index],
        ]:
            raise ValueError("Disagreement with benchmark paired intervals")


def report(directory, control):
    proof, receipt, measurements = inspect_seal(directory)
    old = load(PRIOR / "evidence/external.json")
    history, prior, timings = inspect_seal(control)
    if prior != old["submission"] or any(
        proof[k] != history[k]
        for k in ("packet", "order", "runner", "cases", "command", "workers", "timeout")
    ):
        raise ValueError("The two sealed runs used different rosters or procedures")
    board = published(Leaderboard())
    idx = {k: c for c in board.cohorts.values() for k in c.cases}
    if tuple(LABELS[k] for k in stats.METHODS[2:]) != stats.LABELS[2:]:
        raise ValueError("Wrong external labels")
    result = {}
    for panel, n in pack.SIZES.items():
        source = board.root / f"results/matched/{panel}.csv"
        fresh = directory / f"scores/{panel}.csv"
        jade = control / f"scores/{panel}.csv"
        prior_info = old["panels"][panel]
        if (
            sha(jade) != prior_info["score_sha256"]
            or sha(source) != prior_info["baseline_sha256"]
        ):
            raise ValueError("Scores of a prior run changed")
        combined = read_scores(board, panel, source, METHODS)
        combined.update(read_scores(board, panel, jade, ["jade"]))
        combined.update(read_scores(board, panel, fresh, ["truss"]))
        rows = measurements[panel]
        for name, cache in (("truss", rows), ("jade", timings[panel])):
            if (
                len(cache) != n
                or cache.keys() != combined[name].keys()
                or any(
                    (r["status"] != "ok") != (combined[name][i].failure == "docking")
                    for i, r in cache.items()
                )
            ):
                raise ValueError("Attempt log and scoring table differ")
        groups = {k: idx[k].cases[k].group for k in rows}
        data = stats.inspect(stats.tabulate(combined, groups))
        stats.compare_control(data, prior_info)
        for k in (1, 2):
            cross_check(combined, groups, k, data)
        common = [
            i for i in rows if all(combined[k][i].seconds is not None for k in METHODS)
        ]
        timing = [
            times([c[i]["seconds"] for i in common]) for c in (rows, timings[panel])
        ]
        timing.extend(
            times([combined[m][i].seconds for i in common]) for m in stats.METHODS[2:]
        )
        sites = dict(Counter(idx[k].cases[k].site for k in rows))
        if (
            timing[1:] != prior_info["timing_common"]
            or sites != prior_info["site_counts"]
        ):
            raise ValueError("Control timing or pocket definitions differ")
        result[panel] = dict(
            **data,
            score_sha256=sha(fresh),
            baseline_sha256=sha(source),
            jade_sha256=sha(jade),
            timing_common=timing,
            truss_all=times([r["seconds"] for r in rows.values()]),
            calls=dict(Counter(r["status"] for r in rows.values())),
            site_counts=sites,
        )
        print(panel, n, data["hits"], data["delta_interval"][1:3], data["failures"])
    return dict(
        freeze=sha(ROOT / "evidence/freeze.json"),
        archive=load(ROOT / "evidence/freeze.json")["archive_sha256"],
        reference=sha(PRIOR / "evidence/external.json"),
        scripts={
            f"{code.name}/{name}": sha(code / "external" / name)
            for code, names in (
                (PRIOR, ("pack.py", "infer.py", "submission.py")),
                (ROOT, ("judge.sh", "report.py", "stats.py")),
            )
            for name in names
        },
        benchmark=old["benchmark"],
        submission=receipt,
        methods=stats.METHODS,
        labels=stats.LABELS,
        group_fields=stats.FIELDS,
        bootstrap=stats.BOOTSTRAP,
        panels=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "control", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    save(a.output, report(a.directory, a.control))
