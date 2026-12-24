"""Validate matched timing receipts and summarize complete end-to-end commands."""

from argparse import ArgumentParser
import csv
from gzip import GzipFile
from io import TextIOWrapper
import json
import math
from pathlib import Path
from statistics import fmean, median

from benchmarks.pareto.analysis import percentile
from benchmarks.pareto.run import order
from benchmarks.pareto.stage import sha
from .report import registration


def records(root, treatments, *, pilot=False):
    if not treatments or len(set(treatments)) != len(treatments):
        raise ValueError("Name each timed command exactly once")
    meta = {k: json.loads((root / k / "study.json").read_text()) for k in treatments}
    first = meta[treatments[0]]
    shared = {k: v for k, v in first.items() if k not in {"identity", "settings"}}
    roster = list(map(tuple, first["rows"]))
    if (
        len(set(roster)) != len(roster)
        or not roster
        or first["methods"] != ["first"]
        or first["modes"] != 1
        or first["threads"] != 1
        or first["seed"] != 17
        or not first["lanes"]
    ):
        raise ValueError("Invalid timing protocol")
    if not pilot and (set(roster) != registration().keys() or None in first["lanes"]):
        raise ValueError("Use the full panel and pinned CPU lanes")
    for key, group in meta.items():
        if (
            any(group[k] != v for k, v in shared.items())
            or not group["settings"].endswith("-box")
            or int((root / key / "finished").read_text()) != len(roster)
        ):
            raise ValueError("The timed commands did not share the same inputs and resources")
    for panel, key in roster:
        cpu = None
        for n, arm in enumerate(sorted(treatments, key=lambda t: order(f"{panel}/{key}/{t}"))):
            path = root / arm / panel
            info = json.loads((path / (key + ".json")).read_text())
            if n == 0:
                cpu = info["cpu"]
            if (
                (info["panel"], info["case"]) != (panel, key)
                or info["order"] != n
                or info["cpu"] != cpu
                or info["cpu"] not in first["lanes"]
                or not all(math.isfinite(info[k]) and info[k] > 0 for k in ("seconds", "cpu_seconds"))
            ):
                raise ValueError("Unpaired, reordered or invalid elapsed times")
            error = info.get("error", "")
            if not error:
                record = info["methods"]["first"]
                if info["status"] != 0 or record["sha256"] != sha(path / "first" / (key + ".sdf")):
                    raise ValueError("Timed pose has changed")
            elif error not in ("timeout", "engine"):
                raise ValueError("Unknown inference failure")
            yield dict(
                panel=panel,
                case=key,
                method=arm,
                settings=meta[arm]["settings"],
                cpu=cpu,
                order=n,
                error=error,
                seconds=info["seconds"],
                cpu_seconds=info["cpu_seconds"],
            )


def summarize(rows):
    by_method = {}
    failed = set()
    for row in rows:
        k = (row["panel"], row["case"])
        if row["error"]:
            failed.add(k)
        by_method.setdefault(row["method"], {})[k] = row
    matched = set.intersection(*(set(v) for v in by_method.values())) - failed
    if not matched:
        raise ValueError("No successful cases shared by all commands")
    result = {}
    for tag, values in by_method.items():
        elapsed = sorted(r["seconds"] for k, r in values.items() if k in matched)
        cpu = sorted(r["cpu_seconds"] for k, r in values.items() if k in matched)
        result[tag] = dict(
            total=len(values),
            common_successes=len(matched),
            failed=sum(bool(r["error"]) for r in values.values()),
            mean_s=fmean(elapsed),
            median_s=median(elapsed),
            p95_s=percentile(elapsed, 0.95),
            cpu_mean_s=fmean(cpu),
            all_attempts_mean_s=fmean(r["seconds"] for r in values.values()),
        )
    return result


def write(rows, out):
    with out.open("xb") as fp, GzipFile(filename="", mode="wb", mtime=0, fileobj=fp) as gz:
        with TextIOWrapper(gz, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("treatments", nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    timing = list(records(args.root, args.treatments, pilot=args.pilot))
    print(json.dumps(summarize(timing), indent=2))
    if args.output:
        write(timing, args.output)
