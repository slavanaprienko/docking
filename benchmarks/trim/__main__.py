"""Rebuild or check the public Trim CPU comparison from the saved predictions and clocks."""

import argparse
from itertools import zip_longest
from pathlib import Path
import sys

from benchmarks.box.audit import verify as verify_training
from benchmarks.pareto.study import read, require
from .collect import controls
from .config import CONTROLS, EVIDENCE, ROOT, is_trim
from .graphics import interactive, reference
from .ledger import load
from .report import compact, report
from .results import CSV, comparison, tables


def check_controls(directory, checkout):
    """Match all saved external runs to the pinned benchmark project."""
    sys.path.insert(0, str(checkout.resolve()))
    rows = read(directory / "controls.csv.gz")
    total = 0
    for total, (saved, expected) in enumerate(zip_longest(rows, controls(checkout)), start=1):
        require(
            saved is not None and expected is not None and saved == {k: str(v) for k, v in expected.items()},
            f"External result differs at row {total}",
        )
    return total


def check_readme(contents, groups):
    for part in compact(groups):
        require(contents.count(part) == 1, "Missing, repeated or outdated CPU results in the README")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.trim", description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify saved files and README without editing")
    parser.add_argument("--baselines", type=Path, help="Also match records to a docking-benchmarks checkout")
    parser.add_argument("--evidence", type=Path, default=EVIDENCE, help="Read a separate sealed CPU run")
    parser.add_argument("--output", type=Path, default=ROOT, help="Directory for its CSV, plot and report")
    parser.add_argument("--html", type=Path, help="Write a standalone interactive chart to this file")
    args = parser.parse_args(argv)
    if args.html and args.html.suffix.lower() != ".html":
        parser.error("Use an .html path for the interactive chart")
    published = args.evidence.resolve() == EVIDENCE.resolve()
    if not published and args.output.resolve() == ROOT.resolve():
        parser.error("Use a separate --output directory for a new run")
    study = load(args.evidence)
    for model, digest in verify_training(args.baselines).items():
        require(study.config["weights"][model] == digest, f"Unexpected {model} weights in measured commands")
    n = len(study.cases)
    settings = sum(is_trim(key) for key in study.values)
    print(f"Verified {n * settings:,} timed Trim calls and {n * len(CONTROLS):,} external results.")
    if args.baselines:
        total = check_controls(args.evidence, args.baselines)
        require(total == n * len(CONTROLS), "Missing external cases")
        print(f"Matched all {total:,} external results to docking-benchmarks.")
    csv = comparison(study)
    groups = tables(csv)
    artifacts = {
        args.output / CSV.name: csv,
        args.output / "reference.svg": reference(groups["occupied"]),
        args.output / "COMPARISON.md": report(study, groups),
    }
    if args.check:
        for path, value in artifacts.items():
            require(path.read_text(encoding="utf-8") == value, f"Outdated result file {path.name}")
        if published:
            check_readme((ROOT.parents[1] / "README.md").read_text(encoding="utf-8"), groups)
            print("Verified the README.")
        print("Verified the CSV, chart and report.")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for path, value in artifacts.items():
            path.write_text(value, encoding="utf-8")
            print("Wrote", path.name)
    if args.html:
        args.html.write_text(interactive(groups, study.config["processor"]), encoding="utf-8")
        print("Wrote", args.html)


if __name__ == "__main__":
    main()
