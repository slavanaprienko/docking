"""Audit paired pose recovery in a tidy external benchmark CSV."""

import argparse
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np


RANKS = ("first", "top9")
METRICS = ("geom", "valid", "joint26", "joint8", "joint120")
IDENTIFIERS = ("case", "panel", "group", "cluster", "arm")
OUTCOMES = tuple(f"{metric}_{rank}" for metric in METRICS for rank in RANKS)
REQUIRED_FIELDS = (*IDENTIFIERS, "status", *OUTCOMES)
DEFAULT_DRAWS = 10_000
DEFAULT_SEED = 6206
MAX_DRAW_CELLS = 262_144


@dataclass
class Case:
    group: str
    cluster: str
    arms: dict = field(default_factory=dict)


def read_panel(stream, requested):
    """Validate every row and return the requested panel's paired records.

    Case and group identifiers are scoped to a panel. A status other than
    'ok' denotes failure and requires explicit zeroes for every outcome.
    """
    reader = csv.DictReader(stream, strict=True)
    columns = reader.fieldnames or []
    invalid = [name for name in REQUIRED_FIELDS if columns.count(name) != 1]
    if invalid:
        raise ValueError("Expected exactly one column for each of " + ", ".join(invalid))
    panels, group_clusters = {}, {}
    for row in reader:
        line = f"Line {reader.line_num}"
        identifiers = [row[name] for name in IDENTIFIERS]
        if any(not name or name.strip() != name for name in identifiers):
            raise ValueError(f"{line} requires nonempty identifiers without surrounding whitespace")
        case_id, panel, group, cluster, arm = identifiers
        status = row["status"]
        if not status or status.strip() != status:
            raise ValueError(f"{line} requires a nonempty status without surrounding whitespace")
        fields = [row[name] for name in OUTCOMES]
        if any(value not in ("0", "1") for value in fields):
            raise ValueError(f"{line} requires binary outcomes written as 0 or 1")
        outcomes = bytes(map(int, fields))
        if status != "ok" and any(outcomes):
            raise ValueError(f"{line} has a positive outcome for a failed arm")
        if any(first > top9 for first, top9 in zip(outcomes[::2], outcomes[1::2])):
            raise ValueError(f"{line} has a first outcome greater than its top9 outcome")
        for geom, valid, joint26, joint8, joint120 in (outcomes[::2], outcomes[1::2]):
            if not joint8 <= joint120 <= joint26 <= min(geom, valid):
                raise ValueError(f"{line} violates the joint endpoint hierarchy")
        # At rank one both observations refer to the same pose. The best
        # geometric and physically valid poses within nine may be different.
        if outcomes[4] != (outcomes[0] & outcomes[2]):
            raise ValueError(f"{line} has inconsistent first-pose joint recovery")
        cases = panels.setdefault(panel, {})
        if case_id not in cases:
            cases[case_id] = Case(group, cluster)
        case = cases[case_id]
        if (case.group, case.cluster) != (group, cluster):
            raise ValueError(f"{line} assigns case {case_id!r} to inconsistent groups or clusters")
        if group_clusters.setdefault((panel, group), cluster) != cluster:
            raise ValueError(f"{line} assigns group {group!r} to multiple dependency clusters")
        if arm in case.arms:
            raise ValueError(f"{line} repeats panel {panel!r}, case {case_id!r}, arm {arm!r}")
        case.arms[arm] = (status == "ok", outcomes)
    for panel, cases in panels.items():
        roster = next(iter(cases.values())).arms.keys()
        for case_id, case in cases.items():
            if case.arms.keys() != roster:
                raise ValueError(f"Case {case_id!r} has an inconsistent arm roster in panel {panel!r}")
    if requested not in panels:
        raise ValueError(f"Unknown or empty panel {requested!r}")
    return panels[requested]


def subset_cases(cases, panel, stream, subset):
    """Reproduce a registered exclusion on an exact case and cluster match."""
    if subset not in ("no-fixtures", "no-pb115"):
        raise ValueError("Unsupported PoseX subset")
    reader = csv.DictReader(stream, strict=True)
    fields = reader.fieldnames or []
    for name in ("case", "panel", "group", "cluster", "fixture", "no_pb115"):
        if fields.count(name) != 1:
            raise ValueError(f"Expected a single {name!r} column in the case table")
    retained, observed = set(), set()
    for row in reader:
        if row["panel"] != panel:
            continue
        key = row["case"]
        if key in observed or key not in cases:
            raise ValueError(f"Unexpected or repeated case {key!r}")
        observed.add(key)
        if (row["group"], row["cluster"]) != (cases[key].group, cases[key].cluster):
            raise ValueError(f"Case {key!r} has inconsistent groups or clusters")
        if any(row[name] not in ("0", "1") for name in ("fixture", "no_pb115")):
            raise ValueError("Expected binary fixture and no_pb115 values")
        if ((subset == "no-fixtures" and row["fixture"] == "0") or
                (subset == "no-pb115" and row["no_pb115"] == "1")):
            retained.add(key)
    if observed != cases.keys():
        raise ValueError("Case table does not cover the full panel")
    if not retained:
        raise ValueError("The requested subset is empty")
    return {key: row for key, row in cases.items() if key in retained}


def cluster_intervals(numerators, denominators, draws, seed):
    """Resample sorted dependency clusters for both weightings and ranks."""
    cluster_count = denominators.shape[1]
    if cluster_count < 2:
        return [[None, None], [None, None]]
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, 2, 2))
    batch_size = max(1, MAX_DRAW_CELLS // cluster_count)
    for start in range(0, draws, batch_size):
        block = samples[start:start + batch_size]
        indices = rng.integers(cluster_count, size=(len(block), cluster_count))
        for weighting in range(2):
            below = denominators[weighting, indices].sum(axis=1)
            for rank in range(2):
                above = numerators[weighting, :, rank][indices].sum(axis=1)
                block[:, weighting, rank] = 100 * above / below
    return np.quantile(samples, [0.025, 0.975], axis=0).transpose(1, 2, 0).tolist()


def summarize(cases, candidate, baseline, metric="joint120", common=None,
              draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    """Return paired counts, percentage rates and percentage-point contrasts."""
    if not cases or candidate == baseline:
        raise ValueError("Expected a panel and two distinct arms")
    if draws < 1 or seed < 0:
        raise ValueError("Expected positive bootstrap draws and a nonnegative seed")
    roster = next(iter(cases.values())).arms.keys()
    common_arms = sorted({candidate, baseline, *(common or ())}) if common is not None else []
    unknown = ({candidate, baseline} | set(common_arms)) - roster
    if unknown:
        raise ValueError("Unknown arms " + ", ".join(sorted(unknown)))
    selected = [case for case in cases.values() if all(case.arms[arm][0] for arm in common_arms)]
    offset = 2 * METRICS.index(metric)
    votes = np.asarray([[list(case.arms[arm][1][offset:offset + 2]) for arm in (candidate, baseline)]
                        for case in selected], dtype=np.int64).reshape(-1, 2, 2)
    delta = votes[:, 0] - votes[:, 1]

    _, group_first, group_ids, group_sizes = np.unique(
        [case.group for case in selected], return_index=True, return_inverse=True, return_counts=True)
    _, cluster_ids, cluster_sizes = np.unique(
        [case.cluster for case in selected], return_inverse=True, return_counts=True)
    group_cluster = cluster_ids[group_first]
    group_totals = np.zeros((len(group_sizes), 2, 2), dtype=np.int64)
    np.add.at(group_totals, group_ids, votes)
    group_delta = group_totals[:, 0] - group_totals[:, 1]

    numerators = np.zeros((2, len(cluster_sizes), 2))
    np.add.at(numerators[0], cluster_ids, delta)
    np.add.at(numerators[1], group_cluster, group_delta / group_sizes[:, None])
    group_counts = np.bincount(group_cluster, minlength=len(cluster_sizes))
    denominators = np.asarray([cluster_sizes, group_counts], dtype=float)
    intervals = cluster_intervals(numerators, denominators, draws, seed)
    successes = votes.sum(axis=0)
    rates = ((100 * successes / len(selected),
              100 * (group_totals / group_sizes[:, None, None]).mean(axis=0)) if selected else None)

    report = {"population": "common" if common is not None else "all_intended",
              "common_arms": common_arms, "panel_cases": len(cases), "cases": len(selected),
              "reference_receptor_groups": len(group_sizes), "dependency_clusters": len(cluster_sizes)}
    for i, rank in enumerate(RANKS):
        endpoint = {
            "candidate_successes": int(successes[0, i]), "baseline_successes": int(successes[1, i]),
            "gains": int(np.count_nonzero(delta[:, i] > 0)),
            "losses": int(np.count_nonzero(delta[:, i] < 0)),
            "reference_group_gains": int(np.count_nonzero(group_delta[:, i] > 0)),
            "reference_group_losses": int(np.count_nonzero(group_delta[:, i] < 0)),
        }
        for j, weight in enumerate(("case_weighted", "reference_group_weighted")):
            denominator = sum(denominators[j])
            endpoint[weight] = {
                "candidate_pct": float(rates[j][0, i]) if selected else None,
                "baseline_pct": float(rates[j][1, i]) if selected else None,
                "delta_pp": float(100 * sum(numerators[j, :, i]) / denominator) if selected else None,
                "ci95_pp": intervals[j][i],
            }
        report[rank] = endpoint
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("Required CSV columns are " + ", ".join(REQUIRED_FIELDS)
                + ". Failed arms must have zeroes for every outcome. Intervals resample dependency clusters."),
    )
    parser.add_argument("input", type=Path, help="Tidy CSV containing all arms and explicit failure zeroes")
    parser.add_argument("candidate", help="Candidate arm name")
    parser.add_argument("baseline", help="Baseline arm name")
    parser.add_argument("--panel", required=True, help="Name of the panel to report")
    parser.add_argument("--subset", choices=("all", "no-fixtures", "no-pb115"), default="all",
                        help="Drop disclosed fixtures or previous PoseBusters receptor overlaps")
    parser.add_argument("--case-table", type=Path,
                        help="Subset annotations, defaults to posex-cases.csv next to the input")
    parser.add_argument("--metric", choices=METRICS, default="joint120", help="Endpoint (default joint120)")
    parser.add_argument("--common", nargs="+", metavar="ARM",
                        help="Require successful rows for these arms and the compared pair")
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if args.case_table and args.subset == "all":
        parser.error("Use --case-table with an exclusion subset")
    try:
        with args.input.open(encoding="utf-8-sig", newline="") as stream:
            cases = read_panel(stream, args.panel)
        if args.subset != "all":
            table = args.case_table or args.input.with_name("posex-cases.csv")
            with table.open(encoding="utf-8-sig", newline="") as stream:
                cases = subset_cases(cases, args.panel, stream, args.subset)
        estimates = summarize(cases, args.candidate, args.baseline, args.metric,
                              args.common, args.draws, args.seed)
    except (OSError, csv.Error, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"panel": args.panel, "subset": args.subset,
                      "candidate": args.candidate, "baseline": args.baseline,
                      "metric": args.metric, "draws": args.draws, "seed": args.seed, **estimates},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
