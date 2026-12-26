"""Verify the ordering and cumulative yield of up to nine saved poses.

Each success requires both criteria on a single pose. A missing command
counts once as a miss. No filling in missing ranks, sorting or rescoring.
"""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

from benchmarks.box.judge import COLUMNS, blocks
from benchmarks.box.report import outcomes, read, registration
from benchmarks.pareto.study import require
from . import flexibility


def load(table, cases):
    data = defaultdict(lambda: defaultdict(dict))
    with gzip.open(table, "rt", newline="") as stream:
        rows = csv.DictReader(stream)
        require(tuple(rows.fieldnames) == COLUMNS, "Different verdict columns")
        for row in rows:
            key = row["panel"], row["case"]
            method = row["method"]
            require(key in cases and method.endswith("/first"), "Unknown case or mode")
            rank = int(row["rank"])
            results = data[method][key]
            require(1 <= rank <= 9 and rank not in results, "Unexpected rank")
            if row["error"] == "inference":
                require(
                    rank == 1 and not row["pose"] and row["checks"] == "-" * 20,
                    "An inference failure cannot supply a pose",
                )
            results[rank] = read(row)
    require(bool(data), "No scored methods")
    for method, scores in data.items():
        require(scores.keys() == cases.keys(), "Incomplete method")
        for key, by_rank in scores.items():
            require(
                sorted(by_rank) == list(range(1, len(by_rank) + 1)),
                "Ranks must be contiguous",
            )
            values = tuple(by_rank[i] for i in sorted(by_rank))
            require(values[0].pose or len(values) == 1, "Failed command has poses")
            scores[key] = values
    return {name: dict(out) for name, out in data.items()}


def verify(data, folder):
    """Compare every evaluated rank with its original block in the sealed SDF."""
    for method, results in data.items():
        name, mode = method.split("/")
        require(name.isalnum() and mode == "first", "Invalid command")
        base = folder / name
        for (panel, key), scores in results.items():
            receipt = json.loads((base / panel / (key + ".json")).read_bytes())
            require(
                (panel, key) == (receipt["panel"], receipt["case"]),
                "Incorrect pose identity",
            )
            source = blocks(base, panel, key, mode, receipt, 9)
            wanted = [sha256(s.encode()).hexdigest() if s else "" for s in source]
            require(
                wanted == [r.pose for r in scores], "Missing, changed or reordered pose"
            )


def counts(results, keys):
    rows = [results[k] for k in keys]
    metric = {c: {} for c in ("near", "hit")}
    for field in metric:
        for rank in (1, 3, 5, 9):
            metric[field][rank] = sum(
                any(getattr(r, field) for r in poses[:rank]) for poses in rows
            )
    return dict(
        n=len(rows),
        poses=sum(bool(r.pose) for poses in rows for r in poses),
        errors=sum(r.failed for poses in rows for r in poses),
        missing=sum(not poses[0].pose for poses in rows),
        full=sum(len(poses) == 9 for poses in rows),
        **metric,
    )


def summary(table, folder=None, original=None):
    cases = registration()
    data = load(table, cases)
    if folder:
        verify(data, folder)
    if original:
        first = outcomes([original], cases)
        for name, method in data.items():
            require(
                name in first
                and {k: ranks[0] for k, ranks in method.items()} == first[name],
                "First-pose decisions changed during the shortlist evaluation",
            )
    rotors = flexibility.load()
    groups = defaultdict(list)
    for key, case in cases.items():
        groups["all"].append(key)
        groups[case.family].append(key)
        groups["rotors/" + flexibility.band(rotors[key])].append(key)
        if case.site in {"independent", "occupied"}:
            groups["independent"].append(key)
    report = {}
    for method, results in sorted(data.items()):
        require(any(len(x) == 9 for x in results.values()), "Only first poses supplied")
        report[method] = {
            label: counts(results, keys) for label, keys in groups.items()
        }
    return report


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("--predictions", type=Path, help="Sealed raw prediction folder")
    p.add_argument("--original", type=Path, help="First-pose verdicts to cross-check")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    records = summary(args.scores, args.predictions, args.original)
    for name, groups in records.items():
        print(name, groups["all"])
    if args.out:
        args.out.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
