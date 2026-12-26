"""Track gains and losses on the paired top-pose endpoint, including physical failures."""

from argparse import ArgumentParser
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

from benchmarks.box.report import outcomes, read, registration
from benchmarks.pareto.study import read as read_table
from benchmarks.trim.ledger import load_controls
from .compare import CONTROLS

# Zero-based indices in the pinned docking_benchmarks.protocol.FLAGS.
STRAIN = 13
COFACTORS = frozenset({15, 16, 18, 19})


def event(row):
    """Assign every pose to one category so counts add up to the denominator."""
    vote = read(row)
    if vote.failed:
        return "failed"
    if not vote.near:
        return "outside"
    if vote.hit:
        return "valid"
    flags = {j for j, k in enumerate(row["checks"]) if k == "0"}
    if flags == {STRAIN}:
        return "strain_only"
    if COFACTORS & flags:
        return "cofactor_involved"
    return "other_physical"


def paired(paths, before, after, family=None):
    cases = registration()
    scores = outcomes(paths, cases)
    controls = load_controls(read_table(CONTROLS), cases)
    if set(controls).intersection(scores):
        raise ValueError("A measured method shadows a frozen control")
    if before == after or {before, after}.difference(controls, scores):
        raise ValueError("Specify two distinct methods in the score files")
    sample = {k for k, c in cases.items() if family is None or c.family == family}
    if not sample:
        raise ValueError("Unknown panel family")
    data = {before: {}, after: {}}
    for name in set(data).intersection(controls):
        for key in sample:
            value = controls[name][key]
            data[name][key] = dict(
                pose=value.pose,
                error=value.error if value.pose else "inference",
                rmsd=str(value.rmsd) if value.rmsd is not None else "",
                checks=value.checks,
                near=str(int(value.near)),
                hit=str(int(value.hit)),
            )
    for path in paths:
        with gzip.open(path, "rt", newline="") as f:
            for row in csv.DictReader(f):
                name = row["method"]
                key = row["panel"], row["case"]
                if name in data and key in sample and row["rank"] == "1":
                    data[name][key] = row
    same = 0
    conflicts = 0
    table = Counter()
    left, right = Counter(), Counter()
    for key in sorted(sample):
        a, b = (data[k][key] for k in (before, after))
        first, second = event(a), event(b)
        left[first] += 1
        right[second] += 1
        table[first, second] += 1
        if a["pose"] and a["pose"] == b["pose"]:
            same += 1
            conflicts += any(a[k] != b[k] for k in ("checks", "rmsd", "error"))
    return dict(
        n=len(sample),
        same_pose=same,
        changed_outcome_on_identical_pose=conflicts,
        before=before,
        after=after,
        categories={before: dict(sorted(left.items())), after: dict(sorted(right.items()))},
        gains={a: count for (a, b), count in table.items() if a != b and b == "valid"},
        losses={b: count for (a, b), count in table.items() if a != b and a == "valid"},
        transitions={a + "/" + b: count for (a, b), count in sorted(table.items())},
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("scores", type=Path, nargs="+")
    p.add_argument("--family")
    args = p.parse_args()
    print(
        json.dumps(paired(args.scores, args.before, args.after, args.family), indent=2)
    )
