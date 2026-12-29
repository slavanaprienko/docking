"""Match one sealed Saros submission with the original seven CPU comparisons."""

import argparse
from collections import Counter
from pathlib import Path

from docking_benchmarks.case import LABELS
from docking_benchmarks.cpu.launch import METHODS
from docking_benchmarks.leaderboard.matched import published
from docking_benchmarks.leaderboard.model import Leaderboard, cluster_interval
from docking_benchmarks.leaderboard.panel import read_scores
from research.keystone.external.report import inspect_seal
from research.rapids.external import pack
from research.rapids.external.report import times, save
from research.tributary.kit import sha, load
from research.tributary.verify import check
from .. import receipt, release
from . import stats

JADE = receipt.TRUSS.parents[1] / "rapids/evidence/external.json"


def match(directory, previous, expected):
    _, archive, timings = inspect_seal(directory)
    check(archive == previous["submission"], "prior submission")
    check(
        all(
            expected[key] == archive[key]
            for key in (
                "packet",
                "order",
                "runner",
                "cases",
                "command",
                "workers",
                "timeout",
            )
        ),
        "same inputs, invocation and case order",
    )
    return timings


def compare(groups, outcomes, data):
    """Use the independent evaluator to cross-check paired estimates and limits."""
    totals = Counter(groups.values())
    for j, name in enumerate(stats.METHODS[1:], 1):
        changes = Counter()
        for key, g in groups.items():
            changes[g] += int(outcomes["saros"][key].valid) - int(
                outcomes[name][key].valid
            )
        for macro, label in ((False, "delta"), (True, "delta_macro")):
            reference = cluster_interval(totals, changes, equal_groups=macro)
            check(
                reference
                and stats.rounded(x / 100 for x in reference)
                == [data[label][j], *data[label + "_interval"][j]],
                "independent paired interval",
            )


def report(directory, truss, jade):
    frozen = receipt.fitted(receipt.FOLDER)
    held, decision = receipt.validation(receipt.FOLDER, frozen)
    check(decision["eligible"], "qualification")
    registered = release.registered(receipt.FOLDER, frozen, held)
    proof, current, measurements = inspect_seal(directory)
    receipt.timeline(registered["result"]["measured"], current["sealed"])
    control = receipt.TRUSS / "external.json"
    previous = load(control)
    old = load(JADE)
    logs = {
        "saros": measurements,
        "truss": match(truss, previous, proof),
        "jade": match(jade, old, proof),
    }
    board = published(Leaderboard())
    sites = {k: c.cases[k] for c in board.cohorts.values() for k in c.cases}
    check(
        tuple(LABELS[k] for k in stats.METHODS[3:]) == stats.LABELS[3:]
        and set(METHODS) == set(stats.METHODS[3:]),
        "baseline engine names",
    )
    panels = {}
    for panel, n in pack.SIZES.items():
        ref = previous["panels"][panel]
        source = board.root / f"results/matched/{panel}.csv"
        check(sha(source) == ref["baseline_sha256"], "baseline scores")
        scores = read_scores(board, panel, source, METHODS)
        digests = {}
        for name, path in (("saros", directory), ("truss", truss), ("jade", jade)):
            raw = path / f"scores/{panel}.csv"
            digests[name] = sha(raw)
            scores.update(read_scores(board, panel, raw, [name]))
            events = logs[name][panel]
            check(
                len(events) == n
                and events.keys() == scores[name].keys()
                and all(
                    (event["status"] != "ok") == (scores[name][k].failure == "docking")
                    for k, event in events.items()
                ),
                "complete attempts",
            )
        check(
            digests["truss"] == ref["score_sha256"]
            and digests["jade"]
            == ref["jade_sha256"]
            == old["panels"][panel]["score_sha256"],
            "retained control score files",
        )
        rows = measurements[panel]
        groups = {k: sites[k].group for k in rows}
        data = stats.inspect(stats.tabulate(scores, groups))
        stats.compare_control(data, ref)
        compare(groups, scores, data)
        common = [
            k for k in rows if all(scores[m][k].seconds is not None for m in METHODS)
        ]
        timing = [
            times(
                [
                    logs[m][panel][k]["seconds"] if m in logs else scores[m][k].seconds
                    for k in common
                ]
            )
            for m in stats.METHODS
        ]
        boxes = dict(Counter(sites[k].site for k in rows))
        check(
            timing[1:] == ref["timing_common"] and boxes == ref["site_counts"],
            "sites and clocks",
        )
        panels[panel] = dict(
            **data,
            score_sha256=digests["saros"],
            baseline_sha256=sha(source),
            truss_sha256=digests["truss"],
            jade_sha256=digests["jade"],
            timing_common=timing,
            saros_all=times([r["seconds"] for r in rows.values()]),
            calls=dict(Counter(r["status"] for r in rows.values())),
            site_counts=boxes,
        )
        print(
            panel,
            n,
            data["hits"],
            data["delta_interval"][1:4],
            data["failures"],
            flush=True,
        )
    return dict(
        freeze=sha(receipt.FOLDER / "freeze.json"),
        archive=frozen["archive_sha256"],
        reference=sha(control),
        scripts=stats.scripts(),
        benchmark=previous["benchmark"],
        submission=current,
        methods=stats.METHODS,
        labels=stats.LABELS,
        group_fields=stats.FIELDS,
        bootstrap=stats.BOOTSTRAP,
        panels=panels,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "truss", "jade", "output"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    save(a.output, report(a.directory, a.truss, a.jade))
