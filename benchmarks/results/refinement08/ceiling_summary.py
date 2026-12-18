"""Validate and summarize a coordinate-free PoseX full-pool ceiling export."""

import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import re


CONTROLS = ("default", "thorough_fitted", "vina", "raw_native", "pool_ranker", "with_history")
MATCHED = CONTROLS[:-1]
NATIVE_POOL = ("raw_native", "pool_ranker", "with_history")
ENDPOINTS = ("joint26", "joint120")
CONTROL_METRICS = tuple(
    f"{metric}_{rank}" for metric in ("geom", *ENDPOINTS) for rank in ("first", "top9")
)
CONTROL_STATUSES = {"ok", "shared_preparation_failed", "preparation_failed",
                    "prediction_failed", "invalid_prediction", "reference_validation_failed"}
STATUSES = ("hit", "miss", "unavailable_pool", "indeterminate_audit_failure")
SOURCES = {"fresh", "raw_native", "pool_ranker", "with_history", "choice"}
CASE_ID = re.compile(r"cross-[0-9][A-Z0-9]{3}_[A-Z0-9]{1,5}")
ACCESSION = r"UniProt:[A-Z0-9]{6,10}(?:-[1-9][0-9]*)?"
GROUP = re.compile(ACCESSION + r"(?:\|" + ACCESSION + r")*")
COUNTS = (
    "pool_candidates", "near_native_candidates", "checked_near_native",
    "fresh_physical_checks", "audit_failures", "unavailable_checks", "uff120_unavailable",
)
WITNESS = ("status", "witness_id", "witness_rmsd_A", "witness_source", "witness_pb26_passes")
FIELDS = (
    "case", "group", "cluster", "matched", "no_pb115", "pool_status", *COUNTS,
    "geometry_rescanned", "joint120_witness_uff",
    *(f"{endpoint}_{field}" for endpoint in ENDPOINTS for field in WITNESS),
    *(f"{arm}_{field}" for arm in CONTROLS for field in ("status", *CONTROL_METRICS)),
)


def _read(path, *, strict=False):
    path = Path(path)
    options = {"encoding": "utf-8-sig", "newline": ""}
    stream = gzip.open(path, "rt", **options) if path.suffix.lower() == ".gz" else path.open(**options)
    with stream:
        reader = csv.DictReader(stream, strict=True)
        if strict and tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Unexpected ceiling CSV columns")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV line {reader.line_num} has the wrong number of fields")
            yield row


def _integer(value, field):
    if not re.fullmatch(r"[0-9]{1,12}", value):
        raise ValueError(f"Expected nonnegative integer {field}")
    return int(value)


def _binary(value, field):
    if value not in ("0", "1"):
        raise ValueError(f"Expected binary {field}")
    return value == "1"


def _endpoint(row, label, pool, near, checked, failures):
    status = row[f"{label}_status"]
    if status not in STATUSES:
        raise ValueError(f"Unsupported {label} status")
    has_pool = pool > 0
    if (status == "unavailable_pool") == has_pool:
        raise ValueError(f"{label} status contradicts pool availability")
    values = [row[f"{label}_{name}"] for name in WITNESS if name != "status"]
    if status != "hit":
        if any(values):
            raise ValueError(f"{label} has witness fields without a hit")
        if status in ("miss", "indeterminate_audit_failure") and checked != near:
            raise ValueError(f"{label} negative case did not exhaust near-native candidates")
        if (status == "indeterminate_audit_failure" and not failures) or (status == "miss" and failures):
            raise ValueError(f"{label} status contradicts audit failure accounting")
        return {"status": status, "witness": None}

    slot = _integer(values[0], "witness ID")
    try:
        rmsd = float(values[1])
    except ValueError as error:
        raise ValueError("Expected finite witness RMSD") from error
    if (slot >= pool or not math.isfinite(rmsd) or not 0. <= rmsd < 2.
            or values[2] not in SOURCES or values[3] != "26" or not near or not checked):
        raise ValueError(f"Invalid {label} witness")
    return {"status": status, "witness": {"id": slot, "rmsd_A": rmsd, "source": values[2]}}


def _control(row, arm):
    status = row[f"{arm}_status"]
    if status not in CONTROL_STATUSES:
        raise ValueError(f"Unsupported {arm} control status")
    flags = {name: _binary(row[f"{arm}_{name}"], f"{arm}_{name}") for name in CONTROL_METRICS}
    if status != "ok" and any(flags.values()):
        raise ValueError(f"Failed {arm} control has a hit")
    for rank in ("first", "top9"):
        if flags[f"joint120_{rank}"] > flags[f"joint26_{rank}"] or flags[f"joint26_{rank}"] > flags[f"geom_{rank}"]:
            raise ValueError(f"{arm} control violates endpoint nesting")
    for metric in ("geom", *ENDPOINTS):
        if flags[f"{metric}_first"] > flags[f"{metric}_top9"]:
            raise ValueError(f"{arm} control first hit missing from top nine")
    return {"status": status, **flags}


def _observation(row):
    for key in ("case", "cluster"):
        if not CASE_ID.fullmatch(row[key]):
            raise ValueError(f"Invalid public {key} identifier")
    if not GROUP.fullmatch(row["group"]):
        raise ValueError("Invalid public group")
    counts = {name: _integer(row[name], name) for name in COUNTS}
    pool, near, checked, fresh, failures, unavailable, energy_unavailable = counts.values()
    if not (0 <= fresh <= checked <= near <= pool and max(failures, unavailable, energy_unavailable) <= checked):
        raise ValueError("Inconsistent pool or audit counts")
    pool_status = row["pool_status"]
    if pool_status not in {"ok", "shared_preparation_failed"} or (pool_status == "ok") != bool(pool):
        raise ValueError("Inconsistent pool availability")
    rescanned = _binary(row["geometry_rescanned"], "geometry_rescanned")
    if (pool and (not near or fresh) and not rescanned) or (not pool and rescanned):
        raise ValueError("Inconsistent exact geometry rescan flag")
    endpoints = {name: _endpoint(row, name, pool, near, checked, failures) for name in ENDPOINTS}
    if endpoints["joint120"]["status"] == "hit":
        if endpoints["joint26"]["status"] != "hit" or row["joint120_witness_uff"] != "pass":
            raise ValueError("Energy witness must also satisfy PB26")
    elif row["joint120_witness_uff"]:
        raise ValueError("Energy witness flag without a joint120 hit")
    controls = {arm: _control(row, arm) for arm in CONTROLS}
    for arm in NATIVE_POOL:
        if controls[arm]["geom_top9"] and not near:
            raise ValueError(f"{arm} geometric hit absent from the full pool")
        for metric in ENDPOINTS:
            if controls[arm][f"{metric}_top9"] and endpoints[metric]["status"] != "hit":
                raise ValueError(f"{arm} {metric} hit absent from the full pool")
    matched = _binary(row["matched"], "matched")
    if matched != all(controls[arm]["status"] == "ok" for arm in MATCHED):
        raise ValueError("Matched flag does not agree with public control statuses")
    return {
        "case": row["case"], "group": row["group"], "cluster": row["cluster"],
        "matched": matched, "no_pb115": _binary(row["no_pb115"], "no_pb115"),
        "pool_status": pool_status, **counts, "geometry_rescanned": rescanned,
        "endpoints": endpoints, "controls": controls,
    }


def read_cases(path):
    """Read observations and check field semantics and per-case proof invariants."""
    observations = {}
    for raw in _read(path, strict=True):
        value = _observation(raw)
        if value["case"] in observations:
            raise ValueError("Duplicate public case")
        observations[value["case"]] = value
    if not observations:
        raise ValueError("No cases in the ceiling CSV")
    return observations


def cross_check(observations, public_cases, public_accuracy):
    """Verify the exported cohort and copied controls against released tables."""
    roster = {}
    for row in _read(public_cases):
        if row["panel"] == "cross":
            if row["case"] in roster:
                raise ValueError("Duplicate public cross roster row")
            roster[row["case"]] = row
    if set(roster) != set(observations):
        raise ValueError("Export and public cross case sets differ")
    for identifier, row in roster.items():
        exported = observations[identifier]
        if (any(exported[name] != row[name] for name in ("group", "cluster"))
                or exported["no_pb115"] != _binary(row["no_pb115"], "no_pb115")
                or exported["pool_status"] != row["shared"]
                or bool(exported["near_native_candidates"]) != _binary(row["raw_geom"], "raw_geom")
                or exported["pool_candidates"] != int(row["raw_candidates"] or "0")):
            raise ValueError(f"Public roster differs for {identifier}")
    found = set()
    for row in _read(public_accuracy):
        arm = row["arm"]
        if row["panel"] != "cross" or arm not in CONTROLS:
            continue
        identifier = row["case"]
        key = identifier, arm
        if key in found or identifier not in observations:
            raise ValueError("Duplicate or unexpected public control row")
        found.add(key)
        expected = observations[identifier]["controls"][arm]
        if (expected["status"] != row["status"]
                or any(expected[name] != _binary(row[name], name) for name in CONTROL_METRICS)):
            raise ValueError(f"Public {arm} control differs for {identifier}")
    if len(found) != len(observations) * len(CONTROLS):
        raise ValueError("Missing public control rows")


def _subset(rows):
    n = len(rows)
    available = sum(row["pool_status"] == "ok" for row in rows)
    endpoints = {}
    for label in ENDPOINTS:
        counts = Counter(row["endpoints"][label]["status"] for row in rows)
        hits = counts["hit"]
        sources = Counter(row["endpoints"][label]["witness"]["source"] for row in rows
                          if row["endpoints"][label]["status"] == "hit")
        endpoints[label] = {
            "statuses": {key: counts[key] for key in STATUSES},
            "fraction_of_intended": hits / n if n else None,
            "fraction_of_available_pools": hits / available if available else None,
            "witness_sources": dict(sorted(sources.items())),
            "additional_vs_ranker_top9": sum(
                row["endpoints"][label]["status"] == "hit"
                and not row["controls"]["pool_ranker"][f"{label}_top9"] for row in rows
            ),
        }
    controls = {}
    for arm in CONTROLS:
        items = [row["controls"][arm] for row in rows]
        controls[arm] = {
            "statuses": dict(sorted(Counter(row["status"] for row in items).items())),
            "hits": {name: sum(row[name] for row in items) for name in CONTROL_METRICS},
        }
    return {
        "cases": n, "available_pools": available,
        "geometry_hits": sum(row["near_native_candidates"] > 0 for row in rows),
        "geometry_rescans": sum(row["geometry_rescanned"] for row in rows),
        **{count: sum(row[count] for row in rows) for count in COUNTS},
        "controls": controls, "endpoints": endpoints,
    }


def summarize(observations):
    """Aggregate intended, matched, and no-PB115 cohorts with explicit denominators."""
    rows = list(observations.values())
    return {
        "schema": 1, "geometry_cutoff_A_exclusive": 2.0,
        "subsets": {
            "all": _subset(rows),
            "matched": _subset([row for row in rows if row["matched"]]),
            "no_pb115": _subset([row for row in rows if row["no_pb115"]]),
            "matched_no_pb115": _subset([row for row in rows if row["matched"] and row["no_pb115"]]),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Public ceiling CSV or CSV.gz")
    parser.add_argument("--compare", type=Path, help="Check a published summary JSON before printing")
    parser.add_argument("--public-cases", type=Path, help="Released cross-case roster CSV")
    parser.add_argument("--public-accuracy", type=Path, help="Released paired control accuracy CSV")
    args = parser.parse_args(argv)
    if (args.public_cases is None) != (args.public_accuracy is None):
        parser.error("Supply both public source tables for the cross-check")
    try:
        rows = read_cases(args.input)
        if args.public_cases is not None:
            cross_check(rows, args.public_cases, args.public_accuracy)
        report = summarize(rows)
        if args.compare is not None and json.loads(args.compare.read_text(encoding="utf-8")) != report:
            raise ValueError("Reconstructed report differs from the published summary")
    except (OSError, EOFError, csv.Error, KeyError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
