"""Summarize matched docking times, accuracy and whole-cluster uncertainty."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import json
import math
from numbers import Integral
from pathlib import Path
import re

import numpy as np


ARMS = ("fixed", "vina", "refined")
STATUSES = ("ok", "timeout", "error")
ENDPOINTS = ("geom_first", "geom_top9", "joint26_first", "joint26_top9")
FIELDS = (
    "case", "cluster", "group", "ordinal", "arm", "position", "status", "wall_ns",
    "user_s", "sys_s", "common_s", "extra_s", "modes", *ENDPOINTS,
)
DEFAULT_DRAWS = 10_000
DEFAULT_SEED = 6206
MAX_BATCH_CELLS = 131_072
TIME_METRICS = (
    "wall_ratio_of_sums", "cpu_ratio_of_sums", "median_paired_wall_ratio",
    "median_paired_cpu_ratio", "fraction_faster_wall", "fraction_faster_cpu",
)


@dataclass(frozen=True)
class Observation:
    position: int
    status: str
    wall_s: float
    user_s: float
    sys_s: float
    common_s: float
    extra_s: float
    modes: int
    outcomes: tuple[int, ...]


@dataclass(frozen=True)
class Case:
    name: str
    cluster: str
    group: str
    ordinal: int
    observations: dict[str, Observation]


def _integer(value, field, line):
    if value is None or not re.fullmatch(r"[0-9]{1,19}", value):
        raise ValueError(f"Line {line} requires a nonnegative integer for {field}")
    number = int(value)
    if number > (1 << 63) - 1:
        raise ValueError(f"Line {line} integer out of range for {field}")
    return number


def _seconds(value, field, line):
    try:
        if value is None or value.strip() != value:
            raise ValueError
        seconds = float(value)
        if not math.isfinite(seconds) or not 0 <= seconds <= (1 << 63) - 1:
            raise ValueError
    except ValueError as error:
        raise ValueError(f"Line {line} requires finite nonnegative seconds for {field}") from error
    return seconds


def read_cases(stream):
    """Validate complete matched case rows and return cases in declared order."""
    reader = csv.DictReader(stream, strict=True)
    columns = reader.fieldnames or ()
    if len(set(columns)) != len(columns) or any(name not in columns for name in FIELDS):
        raise ValueError("Expected one column for each of " + ", ".join(FIELDS))
    cases, group_clusters, ordinals = {}, {}, {}
    for row in reader:
        line = reader.line_num
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Line {line} has an unexpected number of fields")
        name, cluster, group, arm, status = (
            row[key] for key in ("case", "cluster", "group", "arm", "status")
        )
        if any(not val or val.strip() != val for val in (name, cluster, group)):
            raise ValueError(f"Line {line} has a missing or malformed identifier")
        if arm not in ARMS or status not in STATUSES:
            raise ValueError(f"Line {line} has an unknown arm or status")
        ordinal, position, wall_ns, modes = (
            _integer(row[field], field, line)
            for field in ("ordinal", "position", "wall_ns", "modes")
        )
        if wall_ns == 0 or not 1 <= position <= 3 or not 0 <= modes <= 9:
            raise ValueError(f"Line {line} has invalid wall_ns, position or modes")
        values = tuple(row[field] for field in ENDPOINTS)
        if any(value not in ("0", "1") for value in values):
            raise ValueError(f"Line {line} requires binary accuracy outcomes")
        outcomes = tuple(map(int, values))
        geom_first, geom_nine, joint_first, joint_nine = outcomes
        if (geom_first > geom_nine or joint_first > joint_nine
                or joint_first > geom_first or joint_nine > geom_nine
                or (modes == 1 and (geom_first != geom_nine or joint_first != joint_nine))):
            raise ValueError(f"Line {line} has inconsistent accuracy outcomes")
        if (status == "ok" and modes == 0) or (status != "ok" and any(outcomes)):
            raise ValueError(f"Line {line} has outcomes or modes inconsistent with status")
        user, system, common, extra = (
            _seconds(row[field], field, line)
            for field in ("user_s", "sys_s", "common_s", "extra_s")
        )
        if group_clusters.setdefault(group, cluster) != cluster:
            raise ValueError(f"Line {line} splits a reference group across dependency clusters")
        if ordinals.setdefault(ordinal, name) != name:
            raise ValueError(f"Line {line} shares an ordinal across cases")
        case = cases.setdefault(name, Case(name, cluster, group, ordinal, {}))
        if (case.cluster, case.group, case.ordinal) != (cluster, group, ordinal):
            raise ValueError(f"Line {line} changes metadata within a case")
        if arm in case.observations:
            raise ValueError(f"Line {line} repeats an arm within a case")
        case.observations[arm] = Observation(
            position, status, wall_ns / 1e9, user, system, common, extra, modes, outcomes,
        )
    if not cases:
        raise ValueError("No timing cases")
    expected = set(next(iter(cases.values())).observations)
    if expected not in ({"fixed", "vina"}, set(ARMS)):
        raise ValueError("Expected fixed and vina, with optional refined")
    for case in cases.values():
        if set(case.observations) != expected:
            raise ValueError("Every case must contain the same complete arm set")
        positions = {row.position for row in case.observations.values()}
        if positions != set(range(1, len(expected) + 1)):
            raise ValueError("Every case must occupy each order position exactly once")
    return tuple(sorted(cases.values(), key=lambda case: case.ordinal))


def _safe_ratio(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def _number(value):
    return float(value) if np.isfinite(value) else None


def _median(values):
    return float(np.median(values)) if len(values) else None


def _arm(rows):
    outcomes = np.array([row.outcomes for row in rows], dtype=int).reshape(-1, len(ENDPOINTS))
    totals = outcomes.sum(axis=0)
    return {
        "n": len(rows),
        "statuses": dict(Counter(row.status for row in rows)),
        "accuracy": {
            key: {"hits": int(value), "fraction": float(value / len(rows)) if rows else None}
            for key, value in zip(ENDPOINTS, totals, strict=True)
        },
        "median_wall_s": _median([row.wall_s for row in rows]),
        "median_cpu_s": _median([row.user_s + row.sys_s for row in rows]),
        "median_user_s": _median([row.user_s for row in rows]),
        "median_sys_s": _median([row.sys_s for row in rows]),
        "median_common_prep_s": _median([row.common_s for row in rows]),
        "median_extra_prep_s": _median([row.extra_s for row in rows]),
        "median_wall_with_prep_s": _median([row.wall_s + row.common_s + row.extra_s for row in rows]),
        "median_modes": _median([row.modes for row in rows]),
    }


def _median_plan(ratios, cluster_ids):
    valid = np.isfinite(ratios)
    order = np.argsort(ratios[valid], kind="stable")
    return ratios[valid][order], cluster_ids[valid][order]


def _repeated_median(counts, plan):
    """Median of a sorted vector after per-cluster integer replication."""
    values, ids = plan
    if not len(ids):
        return np.full(len(counts), np.nan)
    cumulative = np.cumsum(counts[:, ids], axis=1)
    total = cumulative[:, -1]
    low = (total - 1) // 2
    high = total // 2
    low_idx = np.argmax(cumulative > low[:, None], axis=1)
    high_idx = np.argmax(cumulative > high[:, None], axis=1)
    medians = (values[low_idx] + values[high_idx]) / 2
    return np.where(total > 0, medians, np.nan)


class Contrast:
    """Cluster sufficient statistics and paired order statistics for one comparison."""

    def __init__(self, cases, candidate, *, common, n_clusters, cluster_ids):
        left = [case.observations[candidate] for case in cases]
        vina = [case.observations["vina"] for case in cases]
        use = np.array([not common or a.status == b.status == "ok"
                        for a, b in zip(left, vina, strict=True)])
        self.left = [row for row, keep in zip(left, use, strict=True) if keep]
        self.vina = [row for row, keep in zip(vina, use, strict=True) if keep]
        self.ids = cluster_ids[use]
        wall_left, wall_vina = [np.array([row.wall_s for row in arm]) for arm in (self.left, self.vina)]
        cpu_left, cpu_vina = [np.array([row.user_s + row.sys_s for row in arm])
                             for arm in (self.left, self.vina)]
        delta = np.array([row.outcomes for row in self.left], dtype=int).reshape(-1, len(ENDPOINTS))
        delta -= np.array([row.outcomes for row in self.vina], dtype=int).reshape(-1, len(ENDPOINTS))
        self.wins = (delta > 0).sum(axis=0)
        self.losses = (delta < 0).sum(axis=0)
        self.wall = _median_plan(_safe_ratio(wall_vina, wall_left), self.ids)
        self.cpu = _median_plan(_safe_ratio(cpu_vina, cpu_left), self.ids)
        self.totals = np.zeros((n_clusters, 7 + len(ENDPOINTS)))
        np.add.at(self.totals, self.ids, np.column_stack((
            np.ones(len(self.ids)), wall_vina, wall_left, cpu_vina, cpu_left,
            wall_left < wall_vina, cpu_left < cpu_vina, delta,
        )))

        groups = np.array([case.group for case, keep in zip(cases, use, strict=True) if keep])
        _, first, indices, sizes = np.unique(groups, return_inverse=True, return_index=True, return_counts=True)
        means = np.zeros((len(sizes), len(ENDPOINTS)))
        np.add.at(means, indices, delta)
        self.group_totals = np.zeros((n_clusters, 1 + len(ENDPOINTS)))
        np.add.at(self.group_totals, self.ids[first],
                  np.column_stack((np.ones(len(sizes)), means / sizes[:, None])))

    def estimates(self, counts):
        totals = counts @ self.totals
        groups = counts @ self.group_totals
        n, wall_vina, wall_left, cpu_vina, cpu_left, wall_fast, cpu_fast = totals[:, :7].T
        return np.column_stack((
            _safe_ratio(wall_vina, wall_left), _safe_ratio(cpu_vina, cpu_left),
            _repeated_median(counts, self.wall), _repeated_median(counts, self.cpu),
            _safe_ratio(wall_fast, n), _safe_ratio(cpu_fast, n),
            100 * _safe_ratio(totals[:, 7:], n[:, None]),
            100 * _safe_ratio(groups[:, 1:], groups[:, :1]),
        ))

    def report(self, draws):
        point = self.estimates(np.ones((1, len(self.totals)), dtype=np.int64))[0]
        intervals = []
        for index in range(len(point)):
            defined = draws[:, index][np.isfinite(draws[:, index])]
            interval = np.quantile(defined, [0.025, 0.975]).tolist() if len(defined) else None
            intervals.append({"ci95": interval, "defined_draws": len(defined)})
        accuracy = {}
        for j, key in enumerate(ENDPOINTS):
            case = len(TIME_METRICS) + j
            group = case + len(ENDPOINTS)
            accuracy[key] = {
                "wins": int(self.wins[j]), "losses": int(self.losses[j]),
                "case_weighted_delta_pp": _number(point[case]),
                "case_weighted_ci95_pp": intervals[case]["ci95"],
                "case_weighted_defined_draws": intervals[case]["defined_draws"],
                "group_weighted_delta_pp": _number(point[group]),
                "group_weighted_ci95_pp": intervals[group]["ci95"],
                "group_weighted_defined_draws": intervals[group]["defined_draws"],
            }
        return {
            "n": len(self.ids), "groups": int(self.group_totals[:, 0].sum()),
            "dependency_clusters": len(np.unique(self.ids)), "accuracy": accuracy,
            "timing": {
                name: {"estimate": _number(point[i]), **intervals[i]}
                for i, name in enumerate(TIME_METRICS)
            },
            "median_wall_s": {key: _median([row.wall_s for row in arm])
                              for key, arm in (("candidate", self.left), ("vina", self.vina))},
            "median_cpu_s": {key: _median([row.user_s + row.sys_s for row in arm])
                             for key, arm in (("candidate", self.left), ("vina", self.vina))},
        }


def _bootstrap(contrasts, n_clusters, n_cases, draws, seed):
    """Use one shared dependency-cluster draw sequence for every contrast."""
    width = len(TIME_METRICS) + 2 * len(ENDPOINTS)
    if n_clusters < 2:
        return np.empty((len(contrasts), 0, width))
    samples = np.empty((len(contrasts), draws, width))
    rng = np.random.default_rng(seed)
    batch = max(1, MAX_BATCH_CELLS // max(n_clusters, n_cases))
    for start in range(0, draws, batch):
        size = min(batch, draws - start)
        picked = rng.integers(n_clusters, size=(size, n_clusters))
        counts = np.zeros(picked.shape, dtype=np.int64)
        np.add.at(counts, (np.arange(size)[:, None], picked), 1)
        for i, contrast in enumerate(contrasts):
            samples[i, start:start + size] = contrast.estimates(counts)
    return samples


def summarize(cases, *, draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    """Report matched timings and accuracy with percentile cluster intervals.

    Speed ratios divide Vina time by the candidate's time. Faster fractions
    count strict improvements. Failed attempts keep measured durations and zero
    accuracy in the all-intended analysis. Bootstrap draws resample the original
    dependency clusters and recompute metrics on the corresponding paired rows.
    Missing estimates and intervals with no defined bootstrap draws become null.
    """
    if (isinstance(draws, bool) or not isinstance(draws, Integral) or draws < 1
            or isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0):
        raise ValueError("Expected positive integer draws and a nonnegative integer seed")
    if not cases:
        raise ValueError("No timing cases")
    arms = tuple(arm for arm in ARMS if arm in cases[0].observations)
    clusters, ids = np.unique([case.cluster for case in cases], return_inverse=True)
    by_arm = {}
    for arm in arms:
        rows = [case.observations[arm] for case in cases]
        success = [row for row in rows if row.status == "ok"]
        by_arm[arm] = {
            "intended": _arm(rows), "successful": _arm(success),
            "by_order_position": {
                str(position): {
                    "intended": _arm([row for row in rows if row.position == position]),
                    "successful": _arm([row for row in success if row.position == position]),
                }
                for position in range(1, len(arms) + 1)
            },
        }
    keys = [(arm, name, common) for arm in arms if arm != "vina"
            for name, common in (("common_success", True), ("all_intended", False))]
    contrasts = [Contrast(cases, arm, common=common, n_clusters=len(clusters), cluster_ids=ids)
                 for arm, _, common in keys]
    results = _bootstrap(contrasts, len(clusters), len(cases), int(draws), int(seed))
    paired = {arm: {} for arm in arms if arm != "vina"}
    for (arm, name, _), contrast, intervals in zip(keys, contrasts, results, strict=True):
        paired[arm][name] = contrast.report(intervals)
    return {
        "n_cases": len(cases), "reference_groups": len({case.group for case in cases}),
        "dependency_clusters": len(clusters), "reference_arm": "vina",
        "bootstrap_draws": int(draws), "bootstrap_seed": int(seed),
        "arms": by_arm, "paired": paired,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Required CSV columns are " + ", ".join(FIELDS) + ".",
    )
    parser.add_argument("input", type=Path, help="Matched timing outcomes in CSV or CSV.gz")
    parser.add_argument("--out", type=Path, help="Write JSON to this file")
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        options = {"encoding": "utf-8-sig", "newline": ""}
        stream = (gzip.open(args.input, "rt", **options) if args.input.suffix.lower() == ".gz"
                  else args.input.open(**options))
        with stream:
            report = summarize(read_cases(stream), draws=args.draws, seed=args.seed)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out is None:
            print(payload, end="")
        else:
            args.out.write_text(payload, encoding="utf-8")
    except (OSError, EOFError, csv.Error, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
