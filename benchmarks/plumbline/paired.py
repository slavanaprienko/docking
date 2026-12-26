"""Audit a paired CPU comparison including timeouts, order and CPU affinity."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import gzip
import io
import json
import math
from pathlib import Path
import re
from shutil import copyfile

import numpy as np

from benchmarks.box.report import outcomes, registration
from benchmarks.pareto.run import order
from benchmarks.pareto.stage import sha
from benchmarks.pareto.study import require
from .audit import bundle, verify_identity
from .tandem import GNINA, LAUNCH, TIMEOUT, schedule
from .timing import stats

COLUMNS = (
    "panel",
    "case",
    "method",
    "pose",
    "sdf",
    "cpu",
    "started",
    "seconds",
    "cpu_seconds",
    "status",
    "error",
)
SHARED = (
    "lanes",
    "methods",
    "modes",
    "panels",
    "platform",
    "processor",
    "rows",
    "seed",
    "threads",
    "timeout",
)


def export(folder, dest):
    control = json.loads((folder / "gnina/study.json").read_bytes())
    names = schedule(control["models"])[0]
    summary = bundle(folder, names, paired=True)
    docs = {}
    buf = io.StringIO()
    sink = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    sink.writeheader()
    for name in names:
        base = folder / name
        study = json.loads((base / "study.json").read_bytes())
        require(all(study[k] == control[k] for k in SHARED), "Different CPU protocols")
        docs[name] = {k: v for k, v in study.items() if k != "rows"}
        for panel, case in study["rows"]:
            row = json.loads((base / panel / (case + ".json")).read_bytes())
            record = {k: row[k] for k in COLUMNS if k in row}
            record["method"] = name
            first = row["methods"].get("first", {})
            record["pose"] = first.get("pose", "")
            record["sdf"] = first.get("sha256", "")
            sink.writerow(record)
    require(
        list(map(tuple, control["rows"])) == case_order(registration()),
        "Changed case order",
    )
    dest.mkdir(parents=True, exist_ok=False)
    copyfile(folder / "scores.csv.gz", dest / "scores.csv.gz")
    times = dest / "times.csv.gz"
    times.write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    summary.update(protocols=docs, clocks=sha(times))
    (dest / "study.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def case_order(keys):
    return sorted(keys, key=lambda pair: order("schedule/" + "/".join(pair)))


def verify_pair(rows, sequence, lanes):
    """Require a single CPU and successive, non-overlapping commands."""
    require(set(rows) == set(sequence), "Missing paired observation")
    cpu = int(rows[sequence[0]]["cpu"])
    require(cpu in lanes, "Unregistered CPU")
    earliest = None
    for method in sequence:
        row = rows[method]
        require(int(row["cpu"]) == cpu, "CPU changed during a paired trial")
        start = datetime.fromisoformat(row["started"])
        require(start.tzinfo is not None, "No time zone")
        wall, process = float(row["seconds"]), float(row["cpu_seconds"])
        require(
            all(math.isfinite(x) and x > 0 for x in (wall, process)),
            "Invalid timing",
        )
        # The clocks use UTC and a monotonic timer respectively. Allow a
        # small correction of the machine's wall clock during one command.
        require(
            earliest is None or start >= earliest, "Overlapping or reordered commands"
        )
        earliest = start + timedelta(seconds=wall * 0.999 - 0.002)
        require(
            row["error"] in ("", "timeout", "engine", "invalid-sdf"), "Unknown error"
        )
        require(
            (bool(row["error"]) != bool(row["pose"]))
            and (int(row["status"]) == 0 or row["error"] in ("timeout", "engine")),
            "Inconsistent command status",
        )


def ratios(cases, records, name, *, repeats=10000):
    """Ratio of total times including failed invocations on the same cases."""
    from .stability import resample

    groups = defaultdict(lambda: defaultdict(list))
    require(cases.keys() == records.keys(), "Missing paired timing")
    for key, case in sorted(cases.items()):
        row = records[key]
        groups[case.family][case.group].append(
            [1.0]
            + [
                float(row[method][clock])
                for clock in ("seconds", "cpu_seconds")
                for method in ("gnina", name)
            ]
        )
    grouped = {
        family: np.array([np.sum(group, axis=0) for group in clusters.values()])
        for family, clusters in sorted(groups.items())
    }
    require(
        bool(grouped)
        and all(
            np.isfinite(table).all() and (table > 0).all() for table in grouped.values()
        ),
        "Missing or invalid timing",
    )
    totals = np.sum([table.sum(0) for table in grouped.values()], axis=0)[1:]
    # resample scales each column by the same constant. It cancels in the
    # ratio. Pairing is preserved for both clocks in each bootstrap sample.
    samples = resample(grouped, repeats)
    result = {}
    for i, clock in ((0, "seconds"), (2, "cpu_seconds")):
        result[clock] = dict(
            gnina_over_method=float(totals[i] / totals[i + 1]),
            interval=np.quantile(
                samples[:, i] / samples[:, i + 1], [0.025, 0.975]
            ).tolist(),
            shorter=sum(
                float(row[name][clock]) < float(row["gnina"][clock])
                for row in records.values()
            ),
        )
    return result


def check(folder, weights):
    doc = json.loads((folder / "study.json").read_bytes())
    times, scores = folder / "times.csv.gz", folder / "scores.csv.gz"
    require(
        sha(times) == doc["clocks"] and sha(scores) == doc["scores"], "Evidence changed"
    )
    specs = doc["protocols"]
    c = specs["gnina"]
    orders = schedule(c["models"])
    lanes = c["lanes"]
    require(
        c["identity"] == {"binary": GNINA, "launcher": LAUNCH}
        and c["engine"] == "ensemble"
        and c["orders"] == [list(p) for p in orders]
        and c["threads"] == 1
        and c["modes"] == 9
        and c["methods"] == ["first"]
        and c["seed"] == 17
        and c["timeout"] == TIMEOUT
        and c["platform"] == "Linux"
        and c["panels"] == doc["panels"]
        and len(lanes) == len(set(lanes)) > 0
        and set(orders[0]) == set(specs),
        "Paired protocol changed",
    )
    cases = registration()
    methods = outcomes([scores], cases)
    require({k + "/first" for k in specs} == set(methods), "Mismatched commands")
    records = {k: {} for k in cases}
    with gzip.open(times, "rt", newline="") as stream:
        rows = csv.DictReader(stream)
        require(tuple(rows.fieldnames) == COLUMNS, "Changed timing header")
        for row in rows:
            key = row["panel"], row["case"]
            name = row["method"]
            require(
                key in records and name in specs and name not in records[key],
                "Unknown or repeated clock",
            )
            outcome = methods[name + "/first"][key]
            require(
                outcome.pose == row["pose"] and (not row["error"] or outcome.failed),
                "Timing does not match the evaluated pose",
            )
            require(
                re.fullmatch("[0-9a-f]{64}", row["sdf"])
                if outcome.pose
                else not row["sdf"],
                "Missing or unexpected output digest",
            )
            records[key][name] = row
    for i, key in enumerate(case_order(cases)):
        verify_pair(records[key], orders[i % len(orders)], lanes)
    result = {}
    for name, spec in specs.items():
        require(
            all(spec[k] == c[k] for k in SHARED if k != "rows"),
            "Mismatched command settings",
        )
        results = methods[name + "/first"]
        result[name] = dict(
            parameters=None if name == "gnina" else verify_identity(spec, weights),
            hits=sum(row.hit for row in results.values()),
            failures=sum(row.failed for row in results.values()),
            timeouts=sum(case[name]["error"] == "timeout" for case in records.values()),
            wall=stats(float(case[name]["seconds"]) for case in records.values()),
            process=stats(
                float(case[name]["cpu_seconds"]) for case in records.values()
            ),
        )
        if name != "gnina":
            result[name]["paired_ratios"] = ratios(cases, records, name)
            ref = methods["gnina/first"]
            common = [k for k in cases if not ref[k].failed and not results[k].failed]
            result[name]["both_evaluable"] = dict(
                n=len(common),
                hits=sum(results[k].hit for k in common),
                gnina=sum(ref[k].hit for k in common),
            )
    return result


def agreement(previous, current, digests):
    """Compare equivalent output bytes and report any change of verdict."""
    require(
        previous.keys() == current.keys() == digests.keys() and bool(current),
        "Reproduction requires the complete case list",
    )
    both = [k for k, v in previous.items() if v.pose and digests[k]]
    same = [k for k in both if previous[k].pose == digests[k]]
    return dict(
        cases=len(current),
        previous=sum(r.hit for r in previous.values()),
        current=sum(r.hit for r in current.values()),
        predictions_in_both=len(both),
        identical=len(same),
        different_verdict_same_output=sum(
            (previous[k].near, previous[k].hit) != (current[k].near, current[k].hit)
            for k in same
        ),
        gained=sum(v.hit and not previous[k].hit for k, v in current.items()),
        lost=sum(previous[k].hit and not v.hit for k, v in current.items()),
    )


def reproduce(folder, evidence):
    """Compare the paired run to the original results after calling check()."""
    from benchmarks.pareto.study import read
    from benchmarks.trim.ledger import load_controls
    from .compare import CONTROLS
    from .ledger import META, paths
    from .report import studies

    cases = registration()
    fresh = outcomes([folder / "scores.csv.gz"], cases)
    control = load_controls(read(CONTROLS), cases)["GNINA default"]
    # The external study hashes GNINA's full SDF. Our other ledgers hash
    # the normalized first molecule without the title or property fields.
    with gzip.open(folder / "times.csv.gz", "rt", newline="") as stream:
        sdf = {
            (r["panel"], r["case"]): r["sdf"]
            for r in csv.DictReader(stream)
            if r["method"] == "gnina"
        }
    result = dict(gnina=agreement(control, fresh["gnina/first"], sdf))
    result["gnina"]["compared"] = "all output bytes"
    doc = json.loads((folder / "study.json").read_bytes())
    for prefix in studies(evidence):
        meta, table, _ = paths(prefix)
        reference = json.loads(meta.read_bytes())
        common = fresh.keys() & reference["protocols"].keys()
        if not common:
            continue
        require(
            reference["scores"] == sha(table) and doc["panels"] == reference["panels"],
            "Original scores or prediction inputs changed",
        )
        original = outcomes([table], cases)
        for key in common:
            name = key.removesuffix("/first")
            require(name not in result, "Duplicate original profile")
            a, b = reference["protocols"][key], doc["protocols"][name]
            fields = set(META) - {"identity", "processor", "python"}
            require(
                all(a.get(f) == b.get(f) for f in fields), "Docking settings changed"
            )
            require(
                all(
                    a["identity"][f] == b["identity"][f] for f in ("weights", "forces")
                ),
                "Fitted equations changed",
            )
            result[name] = agreement(
                original[key], fresh[key], {k: v.pose for k, v in fresh[key].items()}
            )
            result[name].update(
                compared="first molecular block",
                box_policy_changed=a.get("box_policy") != b.get("box_policy"),
                binary_changed=any(
                    a["identity"][f] != b["identity"][f] for f in ("search", "library")
                ),
            )
    require(result.keys() == doc["protocols"].keys(), "Missing original results")
    return result


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--export", type=Path, help="Original sealed predictions")
    p.add_argument("--weights", type=Path, default=Path(__file__).parent / "weights")
    p.add_argument(
        "--compare-original",
        action="store_true",
        help="Audit the paired run, then compare with the original CPU studies",
    )
    args = p.parse_args()
    if args.export:
        export(args.export, args.folder)
    report = check(args.folder, args.weights)
    if args.compare_original:
        report = reproduce(args.folder, Path(__file__).parent / "evidence")
    print(json.dumps(report, indent=2, sort_keys=True))
