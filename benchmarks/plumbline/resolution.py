"""Keep the physical criterion fixed while checking tighter RMSD tolerances."""

from argparse import ArgumentParser
from bisect import bisect_left
import csv
import gzip
import io
import json
from math import isfinite
from pathlib import Path

from benchmarks.box.report import outcomes, registration
from benchmarks.pareto.study import read, require
from benchmarks.trim.ledger import load_controls
from .astrolabe import FIELDS
from .archipelago import METHODS as REPEATS
from .compare import CONTROLS
from .contrast import compare
from .marlinspike import MEASURES, METHODS
from .outrigger import METHODS as VOTES
from .validation import cases
from .weir import METHODS as WEIR, SCORERS

CUTOFFS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
STUDIES = {
    **{"weir-" + name: WEIR for name in SCORERS},
    "marlinspike": tuple(f"{arm}/{measure}" for arm in METHODS for measure in MEASURES),
    "outrigger": tuple(f"vote/{name}" for name in VOTES),
    "archipelago": REPEATS,
    "vernier": tuple(
        f"{arm}/{choice}"
        for arm in ("covetack", "taffrailstart", "vernier")
        for choice in ("raw", "available", "start/mode")
    ),
    "sandbar": ("mode/base", "mode/bend1", "mode/bend2", "mode/bend3"),
    "precision": ("raw", "average")
    + tuple(
        f"{name}/{steps}" + suffix
        for name in ("leeway", *FIELDS)
        for steps in (1, 2)
        for suffix in ("", "/average")
    ),
}


def bin_index(rmsd, passed):
    """Index of the tightest inclusive cutoff the pose reaches, or a miss."""
    if not passed:
        return len(CUTOFFS)
    value = float(rmsd)
    if not isfinite(value) or value < 0:
        raise ValueError("Invalid RMSD")
    return bisect_left(CUTOFFS, value)


def thresholds(paths):
    panel = registration()
    our = outcomes(paths, panel)
    external = load_controls(read(CONTROLS), panel)
    require(not set(external).intersection(our), "Repeated method")
    counts = {name: [0] * (len(CUTOFFS) + 1) for name in (*external, *our)}
    for name, outputs in external.items():
        for row in outputs.values():
            index = bin_index(row.rmsd, not row.error and row.checks == "1" * 20)
            counts[name][index] += 1
    for path in paths:
        with gzip.open(path, "rt", newline="") as f:
            for row in csv.DictReader(f):
                if row["rank"] == "1":
                    index = bin_index(
                        row["rmsd"], not row["error"] and row["checks"] == "1" * 20
                    )
                    counts[row["method"]][index] += 1
    totals = {}
    for name, rows in (external | our).items():
        values = counts[name]
        require(sum(values) == len(panel), "Missing cases")
        totals[name] = tuple(sum(values[: i + 1]) for i in range(len(CUTOFFS)))
        require(
            totals[name][CUTOFFS.index(2.0)] == sum(x.hit for x in rows.values()),
            "Different primary endpoint",
        )
    return totals


def validation_rows(study):
    return cases("volume" if study == "sandbar" else "backstay")


def export_work(source, destination):
    """Save the per-case stopping decisions separately from the accuracy bins."""
    doc = json.loads(source.read_bytes())
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["pair", "rotors", "rounds", "first", "second", "third"])
    for expected, (row, result), stats in zip(
        validation_rows("archipelago"), doc["rows"], doc["stats"], strict=True
    ):
        require(row == expected and row["split"] == "valid", "Unexpected study row")
        require(
            result
            and len(stats["poses"]) == 3
            and min(stats["poses"]) > 0
            and 1 <= stats["adaptive_rounds"] <= 3
            and stats["rotors"] >= 0,
            "Incomplete round counts",
        )
        writer.writerow(
            [row["pair"], stats["rotors"], stats["adaptive_rounds"], *stats["poses"]]
        )
    with destination.open("xb") as f:
        f.write(gzip.compress(buf.getvalue().encode(), mtime=0))


def export(source, study, path):
    """Export only bins from external validation, with no benchmark answers."""
    data = json.loads(source.read_bytes())
    names = STUDIES[study]
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("pair", *names))
    for expected, (row, result) in zip(
        validation_rows(study), data["rows"], strict=True
    ):
        require(
            row == expected and row["split"] == "valid", "Unexpected validation row"
        )
        writer.writerow(
            [row["pair"]]
            + [
                bin_index(result[name], True) if result else len(CUTOFFS)
                for name in names
            ]
        )
    with path.open("xb") as f:
        f.write(gzip.compress(buf.getvalue().encode(), mtime=0))


def validation(path, study, cutoff):
    names = STUDIES[study]
    limit = CUTOFFS.index(cutoff)
    by_method = {name: {} for name in names}
    with gzip.open(path, "rt", newline="") as f:
        table = csv.DictReader(f)
        require(table.fieldnames == ["pair", *names], "Incorrect validation methods")
        for expected, row in zip(validation_rows(study), table, strict=True):
            key = expected["pair"]
            require(
                key == row["pair"] and None not in row, "Incorrect validation roster"
            )
            for name in names:
                value = int(row[name])
                require(0 <= value <= len(CUTOFFS), "Incorrect validation interval")
                by_method[name][key] = expected, value <= limit
    return by_method


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("study", choices=tuple(STUDIES))
    p.add_argument("--source", type=Path)
    p.add_argument("--file", type=Path)
    p.add_argument("--cutoff", type=float, choices=CUTOFFS, default=2.0)
    p.add_argument("--against")
    p.add_argument("--work", type=Path, help="Save Archipelago round counts")
    args = p.parse_args()
    if args.work:
        if args.study != "archipelago" or not args.source:
            p.error("Round counts require archipelago and --source")
        export_work(args.source, args.work)
    path = args.file or Path(__file__).parent / "evidence" / (
        args.study + ".bins.csv.gz"
    )
    if args.source:
        export(args.source, args.study, path)
    values = validation(path, args.study, args.cutoff)
    if args.against and args.against not in values:
        p.error("Unknown method")
    for name, series in values.items():
        print(name, sum(v for _, v in series.values()), len(series))
        if args.against and args.against != name:
            print(compare(values[args.against], series))
