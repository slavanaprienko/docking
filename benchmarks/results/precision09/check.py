#!/usr/bin/env python3
"""Verify PoseX evidence counts from paired_cases.csv. Python 3.10+; standard library."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import sys

BITS = {"0": False, "1": True}
ENDPOINTS = ("geom_first", "geom_nine", "valid_first", "valid_nine", "joint_first", "joint_nine")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def group(row):
    return tuple(row["reference_receptor_group"]) or ("sequence-group:" + row["dependency_cluster"],)


def select(rows, name):
    tests = {
        "all": lambda r: True,
        "without_disclosed_fixtures": lambda r: not r["disclosed_fixture"],
        "no_pb115_receptor_overlap": lambda r: r["no_pb_receptor_overlap"],
        "frozen_primary_common_vina": lambda r: r["frozen_primary_common_vina"],
        "history_unknown": lambda r: r["history_support"] == "unknown",
        "no_qualifying_history": lambda r: r["history_support"] == "none",
        "with_qualifying_history": lambda r: r["history_support"] in {"below_0p40", "at_least_0p40"},
        "with_prior_below_0p40": lambda r: r["history_support"] == "below_0p40",
        "with_prior_at_least_0p40": lambda r: r["history_support"] == "at_least_0p40",
    }
    return [row for row in rows if tests[name](row)]


def status_counts(rows, arms):
    return {
        "cases": len(rows),
        "reference_entries": len({r["reference_entry"] for r in rows}),
        "reference_receptor_groups": len({group(r) for r in rows}),
        "dependency_clusters": len({r["dependency_cluster"] for r in rows}),
        "official_cross_groups": len({r["official_group"] for r in rows if r["panel"] == "cross"}),
        "common_input_statuses": dict(Counter(r["common_status"] for r in rows)),
        "arms": {
            arm: {
                "status_counts": dict(Counter(r["arms"][arm]["status"] for r in rows)),
                "hit_counts": {
                    ep: sum(r["arms"][arm]["metrics"][ep] for r in rows) for ep in ENDPOINTS
                },
            } for arm in arms
        },
    }


def effects(rows, left, right, endpoint):
    effects_by_group = defaultdict(list)
    deltas = []
    for row in rows:
        delta = int(row["arms"][left]["metrics"][endpoint]) - int(row["arms"][right]["metrics"][endpoint])
        effects_by_group[group(row)].append(delta)
        deltas.append(delta)
    return {
        "gains": deltas.count(1),
        "losses": deltas.count(-1),
        "reference_group_gains": sum(sum(d) > 0 for d in effects_by_group.values()),
        "reference_group_losses": sum(sum(d) < 0 for d in effects_by_group.values()),
        "case_weighted": 100 * sum(deltas) / len(deltas) if deltas else None,
        "reference_group_weighted": (
            100 * sum(sum(d) / len(d) for d in effects_by_group.values()) / len(effects_by_group)
            if effects_by_group else None
        ),
    }


def attribution(rows, left, right):
    counts, clusters = Counter(), Counter()
    for row in rows:
        new, old = (row["arms"][a] for a in (left, right))
        new_ids = [i["candidate_id"] for i in new["ranked"]]
        old_ids = [i["candidate_id"] for i in old["ranked"]]
        if not new_ids or not old_ids:
            counts["missing"] += 1
            continue
        relation = "same" if new_ids[0] == old_ids[0] else "promoted" if new_ids[0] in old_ids else "new"
        counts[relation] += 1
        delta = int(new["metrics"]["joint_first"]) - int(old["metrics"]["joint_first"])
        if delta:
            clusters[row["dependency_cluster"]] += delta
            prefix = "gain_" if delta > 0 else "loss_"
            counts[prefix + relation] += 1
            label = "old_nine_success" if old["metrics"]["joint_nine"] else "old_nine_miss"
            counts[prefix + label] += 1
            changed = new["metrics"]["geom_first"] != old["metrics"]["geom_first"]
            counts[prefix + ("geometry_change" if changed else "validity_change")] += 1
    total = sum(clusters.values())
    return {"counts": dict(counts), "net": total,
            "minimum_net_drop_one": total - max([0, *clusters.values()]),
            "maximum_net_drop_one": total - min([0, *clusters.values()])}


def load_csv(path, summary):
    rows = []
    ids = set()
    dependencies = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row = {key: raw[key] for key in (
                "id", "panel", "reference_entry", "official_group", "dependency_cluster", "common_status",
                "history_support",
            )}
            require(row["panel"] in {"cross", "self"} and
                    re.fullmatch(row["panel"] + r"-[A-Z0-9]{4}_[A-Z0-9]{1,5}", row["id"]) and
                    row["id"] not in ids, "Invalid or repeated case ID")
            ids.add(row["id"])
            row["reference_receptor_group"] = json.loads(raw["reference_receptor_group"])
            require(isinstance(row["reference_receptor_group"], list) and
                    all(isinstance(label, str) for label in row["reference_receptor_group"]),
                    "Invalid reference group")
            cluster = row["dependency_cluster"]
            group_id = (row["panel"], group(row))
            require(dependencies.setdefault(group_id, cluster) == cluster,
                    "Reference group crosses dependency clusters")
            for flag in ("disclosed_fixture", "no_pb_receptor_overlap", "frozen_primary_common_vina"):
                row[flag] = BITS[raw[flag]]
            require(row["history_support"] in {"unknown", "none", "below_0p40", "at_least_0p40"},
                    "Invalid history stratum")
            row["arms"] = {}
            for name in summary["arms"]:
                status = raw[name + "_status"]
                require(re.fullmatch(r"[a-z][a-z0-9_]*", status) and status not in {"pending", "running"}
                        and not status.startswith("awaiting_"), "Invalid arm status")
                ranks = raw[name + "_candidate_ids"].split()
                rmsds = [float(x) for x in raw[name + "_rmsd_A"].split()]
                valid = [BITS[x] for x in raw[name + "_pb26_by_rank"]]
                require(len(ranks) == len(rmsds) == len(valid) <= summary["protocol"]["ranks"] and
                        (status == "ok") == bool(ranks) and (not ranks or row["common_status"] == "ok") and
                        all(x.isdigit() for x in ranks) and len(set(ranks)) == len(ranks) and
                        all(math.isfinite(value) and value >= 0 for value in rmsds), "Invalid pose records")
                geom = [value < summary["protocol"]["rmsd_cutoff_A"] for value in rmsds]
                joint = [g and p for g, p in zip(geom, valid, strict=True)]
                flags = tuple(bit for values in (geom, valid, joint) for bit in (bool(values and values[0]), any(values)))
                metrics = {ep: BITS[raw[name + "_" + ep]] for ep in ENDPOINTS}
                require(tuple(metrics.values()) == flags, "Rank flags do not reproduce case flags")
                row["arms"][name] = {"status": status, "metrics": metrics,
                                     "ranked": [{"candidate_id": int(rank)} for rank in ranks]}
            rows.append(row)
    return rows


def verify_replay(folder, rows):
    """Check the placement report against the case roster and sealed receipt list."""
    table = folder / "replay.csv"
    require(hashlib.sha256(table.read_bytes()).hexdigest() ==
            "57c34d77fc55b1021fe8b30f278d28d6684a5e56194af7c83a850872e848eb05", "Replay table changed")
    expected = {row["id"]: row["common_status"] == "ok" for row in rows}
    checks, counts = {}, Counter()
    with table.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            name = record["id"]
            require(name in expected and name not in checks, "Unexpected replay entry")
            checks[name] = record["receipt_sha256"]
            counts[record["status"]] += 1
            fields = [record[arm + suffix] for suffix in ("_exact", "_max_abs_A")
                      for arm in ("unassisted", "assisted")]
            if expected[name]:
                require(record["status"] == "ok" and fields == ["1", "1", "0", "0"], "Pose mismatch")
            else:
                require(record["status"] == "shared_preparation_failed" and not any(fields), "Failure mismatch")
    require(checks.keys() == expected.keys(), "Missing replay entry")
    plan = "02a61e5df21dad6c153a376f1f9b5d1209730026353ad426ac0dfe6437fde487"
    seal = dict(checks=checks, counts=counts, plan_sha256=plan)
    payload = json.dumps(seal, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    require(hashlib.sha256(payload).hexdigest() ==
            "0a23546486164365f211c0d2c1c2127bd0b6263fd504e070f66eb7304d5273a3", "Replay seal changed")


def verify(folder, *, intervals=None):
    summary = json.loads((folder / "summary.json").read_bytes())
    csv_path = folder / "paired_cases.csv"
    require(summary["schema"] == 1 and hashlib.sha256(csv_path.read_bytes()).hexdigest() == summary["csv_sha256"],
            "CSV digest differs")
    rows = load_csv(csv_path, summary)
    verify_replay(folder, rows)
    require(Counter(row["panel"] for row in rows) == {"cross": 638, "self": 222}, "Intended roster differs")

    def check_group(observed, expected, comparisons):
        if intervals is not None:
            intervals(observed, expected["paired"], comparisons)
        counts = status_counts(observed, expected["arms"])
        require(counts == {key: expected[key] for key in counts}, "Subgroup counts differ")
        for left, right in comparisons:
            actual = expected["paired"][f"{left}_vs_{right}"]
            for endpoint in ENDPOINTS:
                values = effects(observed, left, right, endpoint)
                for key, value in values.items():
                    reported = actual[endpoint][key]
                    if isinstance(reported, dict):
                        reported = reported["delta_pp"]
                    require(value == reported or (
                        value is not None and reported is not None and math.isclose(value, reported, abs_tol=1e-10)
                    ), "Paired counts or effect sizes differ")

    for panel, populations in summary["panels"].items():
        cases = [r for r in rows if r["panel"] == panel]
        for stratum, results in populations.items():
            selected = select(cases, stratum)
            available = results["all_intended"]["paired"]
            check_group(selected, results["all_intended"],
                        [pair for pair in summary["contrasts"] if "_vs_".join(pair) in available])
            for left, right in summary["matched_contrasts"]:
                both = [r for r in selected if all(r["arms"][name]["status"] == "ok" for name in (left, right))]
                check_group(both, results["pairwise_common"][f"{left}_vs_{right}"], [(left, right)])
            for contrast, expected in results.get("first_rank_attribution", {}).items():
                left, right = contrast.split("_vs_")
                require(attribution(selected, left, right) == expected, "Attribution counts differ")
    return len(rows)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent
    print(f"Verified {verify(folder)} paired cases, replay receipts, subgroup counts and point estimates")
