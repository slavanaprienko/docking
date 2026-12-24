"""Paired first-pose comparisons. Only complete, sealed suites are accepted."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import re

from benchmarks.pareto.analysis import intervals
from benchmarks.pareto.stage import PANELS
from benchmarks.pareto.study import FAMILIES, SIZES
from .judge import COLUMNS


@dataclass(frozen=True)
class Case:
    family: str
    group: str
    site: str


@dataclass(frozen=True)
class Score:
    pose: str
    near: bool
    hit: bool
    failed: bool


def registration():
    path = Path(__file__).parents[1] / "pareto" / "nine" / "cases.csv"
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["panel"] in PANELS]
    result = {
        (r["panel"], r["case"]): Case(FAMILIES[r["panel"].removesuffix("-added")], r["group"], r["site"])
        for r in rows
    }
    if len(rows) != 2772 or Counter(p for p, _ in result) != SIZES:
        raise ValueError("Invalid primary panel registration")
    return result


def read(row):
    checks = row["checks"]
    ok = not row["error"]
    if (
        ok
        and not re.fullmatch("[01]{20}", checks)
        or not re.fullmatch("[a-f0-9]{64}", row["pose"])
        and row["error"] != "inference"
    ):
        raise ValueError("Incomplete pose identity or physical checks")
    if ok and not (row["rmsd"] and 0 <= float(row["rmsd"]) < math.inf):
        raise ValueError("Invalid pose RMSD")
    near = bool(ok and float(row["rmsd"]) <= 2.0)
    hit = near and checks == "1" * 20
    if (row["near"], row["hit"]) != (str(int(near)), str(int(hit))):
        raise ValueError("Endpoint must use the same pose and all 20 checks")
    return Score(row["pose"], near, hit, not ok)


def outcomes(files, cases):
    methods = defaultdict(dict)
    for path in files:
        with gzip.open(path, "rt", newline="") as stream:
            rows = csv.DictReader(stream)
            if tuple(rows.fieldnames or ()) != COLUMNS:
                raise ValueError("Unexpected score columns")
            for r in rows:
                if r["rank"] != "1":
                    continue
                incoming = methods[r["method"]]
                key = r["panel"], r["case"]
                if key not in cases or key in incoming:
                    raise ValueError("Unknown or duplicated case")
                incoming[key] = read(r)
    if not methods or any(m.keys() != cases.keys() for m in methods.values()):
        raise ValueError("Missing first-pose decisions")
    return dict(methods)


def published(base, cases):
    """Reuse only verified decisions for these same cases from the earlier host."""
    from benchmarks.pareto.nine_audit import Study

    old = Study()
    outputs = {"0.16/" + name: v for name, v in old.trim.items() if name.endswith("-box")}
    if base is not None:
        outputs.update(old.comparators(base))
    if any(old.cases[key] != (c.site, c.group) for key, c in cases.items()):
        raise ValueError("Published comparison groups changed")
    return {
        name: {key: Score(v[key].pose, v[key].near, v[key].hit, bool(v[key].error)) for key in cases}
        for name, v in outputs.items()
    }


def summary(files, baseline, *, repeats=10000, baselines=None, include_previous=False):
    cases = registration()
    methods = outcomes(files, cases)
    if include_previous or baselines is not None:
        older = published(baselines, cases)
        if methods.keys() & older.keys():
            raise ValueError("Name collision with previous method")
        methods.update(older)
    original = methods[baseline]
    contrasts = [(original, scores) for scores in methods.values()]
    bands = intervals(cases, contrasts, repeats=repeats)
    result = {}
    for (method, scored), interval in zip(methods.items(), bands, strict=True):
        success = {k for k, s in scored.items() if s.hit}
        previous = {k for k, s in original.items() if s.hit}
        distinct = {k for k in cases if original[k].pose != scored[k].pose}
        panel = {p: sum(k[0] == p for k in success) for p in PANELS}
        groups = defaultdict(list)
        for k, c in cases.items():
            groups[c.family, c.group].append(scored[k].hit - original[k].hit)
        means = [sum(v) / len(v) for v in groups.values()]
        result[method] = dict(
            total=len(scored),
            near=sum(v.near for v in scored.values()),
            valid=len(success),
            failed=sum(v.failed for v in scored.values()),
            changed=len(distinct),
            gained=len(success - previous),
            lost=len(previous - success),
            cross_docks=sum(k[0] != "posebusters" for k in success),
            original=sum(not k[0].endswith("-added") for k in success),
            additions=sum(k[0].endswith("-added") for k in success),
            delta_pp=100.0 * (len(success) - len(previous)) / len(scored),
            interval_pp=interval,
            equal_group_delta_pp=100.0 * sum(means) / len(means),
            panels=panel,
            family={f: sum(cases[k].family == f for k in success) for f in dict.fromkeys(FAMILIES.values())},
            site={
                s: sum(cases[k].site == s for k in success) for s in sorted({c.site for c in cases.values()})
            },
        )
    return dict(baseline=baseline, bootstrap=repeats, methods=result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scores", nargs="+", type=Path)
    parser.add_argument("--baseline", default="archive/release")
    parser.add_argument("--repeats", type=int, default=10000)
    parser.add_argument("--previous", action="store_true", help="Include the 0.16 box controls")
    parser.add_argument(
        "--baselines", type=Path, help="Also check the independent docking-benchmarks checkout"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            summary(
                args.scores,
                args.baseline,
                repeats=args.repeats,
                baselines=args.baselines,
                include_previous=args.previous,
            ),
            indent=2,
        )
    )
