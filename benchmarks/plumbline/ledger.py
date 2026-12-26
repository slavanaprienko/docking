"""Publish only scores, timings and provenance after checking the original pose files."""

from argparse import ArgumentParser
import csv
import gzip
import io
import json
import math
from pathlib import Path
from shutil import copyfile

from benchmarks.box.report import outcomes, registration
from benchmarks.pareto.stage import sha
from benchmarks.pareto.study import read, require
from benchmarks.trim.ledger import load_controls
from .audit import bundle, verify_identity
from .compare import CONTROLS
from .timing import collect, stats

CLOCK = ("panel", "case", "method", "pose", "seconds", "cpu_seconds")
META = (
    "budget",
    "seed",
    "modes",
    "sampling",
    "spacing",
    "current",
    "fraction",
    "strain_guard",
    "wall",
    "shortlist",
    "steps",
    "flexible",
    "basin",
    "drift",
    "threads",
    "platform",
    "processor",
    "python",
    "coefficients",
    "forces",
    "total_parameters",
    "identity",
    "timeout",
)


def paths(prefix):
    return tuple(
        prefix.parent / (prefix.name + suffix)
        for suffix in (".json", ".csv.gz", ".times.csv.gz")
    )


def export(folder, studies, prefix):
    info, score, clock = paths(prefix)
    require(
        not any(f.exists() for f in (info, score, clock)),
        "Choose a fresh evidence prefix",
    )
    output = bundle(folder, studies)
    source = folder / "scores.csv.gz"
    protocols = {}
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CLOCK)
    for name in studies:
        base = folder / name
        trial = json.loads((base / "study.json").read_text())
        if "identity" not in trial:
            raise ValueError("Expected timed single-command studies")
        report = collect(base, source)
        tag = report["command"]
        protocols[tag] = {k: trial.get(k) for k in META}
        # Preserve the absence of the field in runs preceding the box check.
        if "box_policy" in trial:
            protocols[tag]["box_policy"] = trial["box_policy"]
        if "repeats" in trial:
            protocols[tag]["repeats"] = trial["repeats"]
        if "coverage" in trial:
            protocols[tag]["coverage"] = trial["coverage"]
        protocols[tag]["sampling"] = trial.get("sampling", "standard")
        protocols[tag]["strain_guard"] = trial.get("strain_guard", False)
        protocols[tag]["workers"] = len(trial["lanes"])
        for panel, case in sorted(registration()):
            r = json.loads((base / panel / (case + ".json")).read_text())
            pose = r.get("methods", {}).get("first", {}).get("pose", "")
            writer.writerow([panel, case, tag, pose, r["seconds"], r["cpu_seconds"]])
    prefix.parent.mkdir(exist_ok=True, parents=True)
    clock.write_bytes(gzip.compress(buf.getvalue().encode("utf8"), mtime=0))
    copyfile(source, score)
    output.update(protocols=protocols, clocks=sha(clock))
    info.write_text(
        json.dumps(output, indent=2, allow_nan=False, sort_keys=True) + "\n"
    )
    return check(prefix, folder / "energy")


def check(prefix, weights):
    info, score, clock = paths(prefix)
    digest = json.loads(info.read_text())
    require(
        sha(score) == digest["scores"] and sha(clock) == digest["clocks"],
        "Evidence changed",
    )
    cases = registration()
    methods = outcomes([score], cases)
    baseline = load_controls(read(CONTROLS), cases)
    common = [
        k for k in cases if all(b[k].seconds is not None for b in baseline.values())
    ]
    require(
        len(common) == 2766 and set(methods) == digest["protocols"].keys(),
        "Timing panels differ",
    )
    measured = {name: {} for name in methods}
    with gzip.open(clock, "rt", newline="") as stream:
        rows = csv.DictReader(stream)
        require(tuple(rows.fieldnames or ()) == CLOCK, "Unrecognized timing columns")
        for row in rows:
            name = row["method"]
            key = (row["panel"], row["case"])
            require(
                name in methods and key in cases and key not in measured[name],
                "Repeated or unknown clock",
            )
            require(row["pose"] == methods[name][key].pose, "Timing for the wrong pose")
            values = (float(row["seconds"]), float(row["cpu_seconds"]))
            require(all(math.isfinite(t) and t > 0 for t in values), "Invalid duration")
            measured[name][key] = values
    table = {}
    for name, protocol in digest["protocols"].items():
        require(set(measured[name]) == set(cases), "Missing timed cases")
        require(
            protocol["threads"] == 1
            and protocol["modes"] == 9
            and protocol["seed"] == 17
            and protocol["budget"] in ("full", "half")
            and protocol["platform"] == "Linux",
            "Timing protocol changed",
        )
        total = verify_identity(protocol, weights)
        table[name] = dict(
            parameters=total,
            hits=sum(r.hit for r in methods[name].values()),
            failures=sum(r.failed for r in methods[name].values()),
            wall=stats(measured[name][k][0] for k in common),
            process=stats(measured[name][k][1] for k in common),
        )
    return table


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("--export", type=Path)
    p.add_argument("--studies", nargs="+")
    p.add_argument("--weights", type=Path, default=Path(__file__).parent / "weights")
    args = p.parse_args()
    if bool(args.export) != bool(args.studies):
        p.error("Use --export and --studies together")
    result = (
        export(args.export, args.studies, args.prefix)
        if args.export
        else check(args.prefix, args.weights)
    )
    for name, m in sorted(result.items(), key=lambda kv: -kv[1]["hits"]):
        print(
            name,
            m["parameters"],
            m["hits"],
            m["failures"],
            *(f"{m['wall'][k]:.4f}" for k in ("mean", "median", "p95")),
        )
