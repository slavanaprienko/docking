"""Compare saved shortlists without treating alternative poses as independent cases."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

from benchmarks.box.report import registration
from benchmarks.pareto.analysis import intervals
from benchmarks.pareto.stage import sha
from benchmarks.pareto.study import require
from .audit import supplement
from .shortlist import DEPTHS, load, summary


@dataclass(frozen=True)
class Recovery:
    hit: bool


def compare(cases, predictions, pairs, *, repeats=10000):
    """Measure paired gains and losses at each depth, resampling protein groups."""
    require(
        bool(pairs) and len(set(pairs)) == len(pairs), "Expected distinct contrasts"
    )
    for left, right in pairs:
        require(
            left != right and left in predictions and right in predictions,
            "Unknown or repeated method",
        )
    endpoints = {}
    for method, scores in predictions.items():
        require(cases.keys() == scores.keys(), "Mismatched panel")
        for k in DEPTHS:
            endpoints[method, k] = {
                key: Recovery(any(p.hit for p in rows[:k]))
                for key, rows in scores.items()
            }
    registered = [(a, b, k) for a, b in pairs for k in DEPTHS]
    comparisons = [(endpoints[a, k], endpoints[b, k]) for a, b, k in registered]
    limits = intervals(cases, comparisons, repeats=repeats)
    result = []
    for (a, b, k), (before, after), ci in zip(
        registered, comparisons, limits, strict=True
    ):
        gain = sum(after[i].hit and not before[i].hit for i in cases)
        loss = sum(before[i].hit and not after[i].hit for i in cases)
        result.append(
            dict(
                control=a,
                method=b,
                depth=k,
                n=len(cases),
                before=sum(row.hit for row in before.values()),
                after=sum(row.hit for row in after.values()),
                gained=gain,
                lost=loss,
                delta_pp=(gain - loss) * 100 / len(cases),
                ci95_pp=ci,
            )
        )
    return result


def identical_first(control, treatment):
    """An unchanged first-pose success rate can conceal different predictions."""
    require(control.keys() == treatment.keys(), "Mismatched panel")
    rows = [(control[k][0], treatment[k][0]) for k in control]
    return dict(
        n=len(rows),
        identical=sum(bool(a.pose) and a.pose == b.pose for a, b in rows),
        different=sum(bool(a.pose and b.pose) and a.pose != b.pose for a, b in rows),
        missing=sum(not a.pose or not b.pose for a, b in rows),
        changed_hits=sum(a.hit != b.hit for a, b in rows),
    )


def analyze(root, *, repeats=10000):
    """Apply both distance thresholds to sealed outputs of the same eight panels."""
    cases = registration()
    primary = {}
    strict = {}
    groups = {}
    parents = []
    for table, first, parent in (
        (
            root / "tandem/nine.csv.gz",
            root / "tandem/scores.csv.gz",
            root / "tandem/study.json",
        ),
        (
            root / "crossbeam.nine.csv.gz",
            root / "crossbeam.csv.gz",
            root / "crossbeam.json",
        ),
    ):
        supplement(table)
        parents.append(json.loads(parent.read_bytes()))
        require(parents[-1]["scores"] == sha(first), "Changed rank-one scores")
        part = summary(table, original=first)
        require(not groups.keys() & part.keys(), "Duplicate method")
        groups.update(part)
        primary.update(load(table, cases))
        strict.update(load(table, cases, cutoff=1.0))
    require(parents[0]["panels"] == parents[1]["panels"], "Different box inputs")
    pairs = [
        (a + "/first", b + "/first")
        for a, b in (
            ("gnina", "lanyard"),
            ("gnina", "rose"),
            ("gnina", "weir"),
            ("gnina", "trident"),
            ("lanyard", "rose"),
            ("rose", "weir"),
            ("weir", "trident"),
        )
    ]
    return dict(
        results=groups,
        control=identical_first(primary["lanyard/first"], primary["rose/first"]),
        valid=compare(cases, primary, pairs, repeats=repeats),
        precise=compare(cases, strict, pairs, repeats=repeats),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "evidence", type=Path, nargs="?", default=Path(__file__).parent / "evidence"
    )
    print(json.dumps(analyze(parser.parse_args().evidence), indent=2, sort_keys=True))
