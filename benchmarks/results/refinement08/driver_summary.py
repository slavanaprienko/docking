"""Recount stagewise PoseX cross-dock recovery from three released tables."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
HASHES = {
    "refinement.csv.gz": "4b0db8647dd44ccc19b420119c2942836c17117e25aec703fd47d7b5ded145ba",
    "selection.csv": "f64fece9525a30057e88b2dad7b45e5ad7f26a8259da44bc8a24a87f8e64f801",
    "ceiling-cases.csv": "174e80989a2894eef94f13d0ccbf85eb135fb19f04def0c9597d0d2d201673e1",
}
STAGES = ("raw_native", "pool_ranker", "choice", "choice_shift")
MATCHED = ("default", "thorough_fitted", "vina", "raw_native", "pool_ranker")
CONTROLS = (*MATCHED, "with_history")
REFINEMENT_ARMS = {*CONTROLS, "choice", "selector_shift", "choice_shift", "history_shift"}
HISTORY = ("history_unknown", "no_qualifying_history", "with_prior_below_0p40", "with_prior_at_least_0p40")
ENDPOINTS = ("joint26_first", "joint26_top9")
PARTS = ("adjusted_first", "adjusted_top9_only", "missed_adjusted_top9_kept_joint",
         "missed_adjusted_top9_discarded_joint", "missed_adjusted_top9_no_pool_hit")
DIGEST = re.compile(r"[a-f0-9]{64}")


@dataclass
class Case:
    group: str
    cluster: str
    matched: bool
    no_pb115: bool
    history: str
    shared: str
    arms: dict = field(default_factory=dict)
    kept_hit: bool = False
    pool_status: str = ""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def flag(row, key):
    require(row[key] in ("0", "1"), f"Invalid {key} for {row['case']}")
    return row[key] == "1"


def csv_rows(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"Unexpected SHA-256 for {path.name}")
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
    require(bool(reader.fieldnames) and len(set(reader.fieldnames)) == len(reader.fieldnames),
            f"Invalid header in {path.name}")
    for row in reader:
        require(None not in row and all(value is not None for value in row.values()), f"Malformed {path.name} row")
        yield row


def by_case(rows):
    data = {}
    for row in rows:
        key = row["case"]
        require(key.startswith("cross-") and key not in data, f"Invalid or duplicate cross case {key}")
        data[key] = row
    return data


def refinement(rows):
    data, group_clusters = {}, {}
    for row in rows:
        key, arm = row["case"], row["arm"]
        require(row["panel"] in ("cross", "self") and key.startswith(row["panel"] + "-"),
                f"Invalid panel assignment for {key}")
        if row["panel"] == "self":
            continue
        identity = (row["group"], row["cluster"], flag(row, "frozen_common_vina"), flag(row, "no_pb115"),
                    row["history_stratum"], row["common_status"])
        require(all(identity[:2]) and identity[4] in HISTORY, f"Invalid dependencies or history for {key}")
        case = data.setdefault(key, (identity, Case(*identity)))
        require(group_clusters.setdefault(identity[0], identity[1]) == identity[1],
                f"Group split between dependency clusters for {key}")
        require(case[0] == identity and arm not in case[1].arms, f"Conflicting or duplicate arm for {key}")
        first, nine = (flag(row, endpoint) for endpoint in ENDPOINTS)
        status = row["status"]
        require(first <= nine <= (status == "ok"), f"Impossible endpoint for {key}/{arm}")
        for rank, value in (("first", first), ("top9", nine)):
            geom, valid = flag(row, f"geom_{rank}"), flag(row, f"valid_{rank}")
            require(value <= min(geom, valid) and (rank == "top9" or value == (geom and valid)),
                    f"Invalid physical/geometry relationship for {key}/{arm}/{rank}")
        case[1].arms[arm] = (status, first, nine)
    return {key: value for key, (_, value) in data.items()}


def attach(key, case, pool, selection):
    require(set(case.arms) == REFINEMENT_ARMS, f"Incomplete refinement arm roster for {key}")
    matching = case.shared == "ok" and all(case.arms[arm][0] == "ok" for arm in MATCHED)
    require(matching == case.matched == flag(pool, "matched") and case.no_pb115 == flag(pool, "no_pb115")
            and case.group == pool["group"] and case.cluster == pool["cluster"], f"Cross-table cohort mismatch for {key}")
    for arm in CONTROLS:
        linked = (pool[f"{arm}_status"], *(flag(pool, f"{arm}_{endpoint}") for endpoint in ENDPOINTS))
        require(case.arms[arm] == linked, f"Cross-table control mismatch for {key}/{arm}")

    total, full_near = int(pool["pool_candidates"]), int(pool["near_native_candidates"])
    kept, near = int(selection["kept"]), int(selection["near"])
    require(0 <= near <= min(full_near, kept) and 0 <= full_near - near <= total - kept
            and min(248, total) <= kept <= min(376, total), f"Impossible selection counts for {key}")
    available = pool["pool_status"] == "ok"
    require(bool(total) == available == (case.shared == "ok") == (case.arms["choice"][0] == "ok"),
            f"Different preparation status for {key}")
    pool_state = pool["joint26_status"]
    require(pool_state in ({"hit", "miss"} if available else {"unavailable_pool"}),
            f"Invalid full-pool status for {key}")
    checked = int(pool["checked_near_native"])
    require(0 <= checked <= full_near and (pool_state != "miss" or (checked == full_near
            and int(pool["audit_failures"]) == int(pool["unavailable_checks"]) == 0)),
            f"Incomplete full-pool miss search for {key}")
    if pool_state == "hit":
        witness = int(pool["joint26_witness_id"])
        rmsd = float(pool["joint26_witness_rmsd_A"])
        require(0 <= witness < total and 0 <= rmsd < 2. and pool["joint26_witness_pb26_passes"] == "26",
                f"Invalid full-pool witness for {key}")
    else:
        require(not any(pool[f"joint26_witness_{field}"] for field in ("id", "rmsd_A", "source", "pb26_passes")),
                f"Unexpected full-pool witness for {key}")

    hit = selection["status"] == "joint_pass"
    if hit:
        require(near and 0 <= int(selection["witness"]) < total and 0 <= float(selection["rmsd_A"]) < 2.
                and DIGEST.fullmatch(selection["pose_sha256"]), f"Invalid kept pose witness for {key}")
    else:
        expected = "shared_preparation_failed" if not available else "no_physical_pass" if near else "no_geometric_hit"
        require(selection["status"] == expected and not any(selection[k] for k in ("witness", "rmsd_A", "pose_sha256")),
                f"Invalid kept pose miss for {key}")
    full = pool_state == "hit"
    require(case.arms["choice"][2] <= hit <= full <= bool(full_near)
            and all(case.arms[arm][2] <= full for arm in ("raw_native", "pool_ranker", "with_history")),
            f"Impossible unchanged-pose coverage for {key}")
    case.kept_hit, case.pool_status = hit, pool_state


def rate(values, groups):
    if not values:
        return {"case_weighted": None, "equal_group": None}
    means = [sum(values[i] for i in indices) / len(indices) for indices in groups.values()]
    return {"case_weighted": sum(values) / len(values), "equal_group": math.fsum(means) / len(means)}


def compare(before, after, groups):
    delta = [b - a for a, b in zip(before, after, strict=True)]
    gains, losses = delta.count(1), delta.count(-1)
    changes = [sum(delta[i] for i in indices) for indices in groups.values()]
    counts = {"before_hits": sum(before), "after_hits": sum(after), "gains": gains, "losses": losses,
              "ties": delta.count(0), "net": gains - losses, "groups_improved": sum(v > 0 for v in changes),
              "groups_declined": sum(v < 0 for v in changes), "groups_tied": changes.count(0)}
    return {**counts, "before_rate": rate(before, groups), "after_rate": rate(after, groups),
            "rate_change": rate(delta, groups)}


def partition(case):
    _, first, nine = case.arms["choice_shift"]
    return PARTS[0] if first else PARTS[1] if nine else PARTS[2] if case.kept_hit else (
        PARTS[3] if case.pool_status == "hit" else PARTS[4])


def cohort(cases):
    cases = sorted(cases.items())
    values = [case for _, case in cases]
    groups = defaultdict(list)
    for i, case in enumerate(values):
        groups[case.group].append(i)
    categories = [partition(case) for case in values]
    counts = Counter(categories)
    transitions = {}
    for a, b in zip(STAGES, STAGES[1:]):
        transitions[f"{a}_to_{b}"] = {
            metric: compare([case.arms[a][i] for case in values], [case.arms[b][i] for case in values], groups)
            for i, metric in enumerate(ENDPOINTS, 1)
        }
    pairs = lambda test: [key for key, case in cases if test(case)]
    return {
        "cases": len(cases), "groups": len(groups), "clusters": len({case.cluster for case in values}),
        "partition": {label: {"count": counts[label], **rate([x == label for x in categories], groups)}
                      for label in PARTS},
        "pool_status": dict(Counter(case.pool_status for case in values)),
        "no_pool_hit_partition_status": dict(Counter(case.pool_status for case, label in zip(values, categories)
                                                     if label == PARTS[4])),
        "kept_joint_cases": sum(case.kept_hit for case in values),
        "adjustment_rescued_unshifted_top9_miss_without_pool_hit": pairs(
            lambda c: c.arms["choice_shift"][2] and not c.arms["choice"][2] and c.pool_status != "hit"),
        "adjusted_top9_without_kept_joint": pairs(lambda c: c.arms["choice_shift"][2] and not c.kept_hit),
        "history_counts": {label: sum(case.history == label for case in values) for label in HISTORY},
        "transitions": transitions,
    }


def summarize(root=HERE, hashes=HASHES, denominators=(638, 612, 244, 236)):
    r, s, p = (csv_rows(root / name, hashes[name]) for name in HASHES)
    cases, selection, pool = refinement(r), by_case(s), by_case(p)
    require(cases.keys() == selection.keys() == pool.keys(), "Input cross-case rosters differ")
    for key, case in cases.items():
        attach(key, case, pool[key], selection[key])
    by_flag = lambda name: {k: c for k, c in cases.items() if getattr(c, name)}
    matched, new = by_flag("matched"), by_flag("no_pb115")
    selected = {"all": cases, "matched": matched, "no_pb115": new,
                "matched_no_pb115": {k: c for k, c in matched.items() if c.no_pb115}}
    require(tuple(map(len, selected.values())) == denominators, "Unexpected cross-dock cohort denominators")
    return {"sha256": dict(hashes), "cohorts": {name: {
        **cohort(view),
        "history_strata": {label: cohort({k: c for k, c in view.items() if c.history == label}) for label in HISTORY},
    } for name, view in selected.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE, help="Directory containing the three released tables")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
