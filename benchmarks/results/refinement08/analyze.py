"""Check and analyze fixed-frame first-pose and top-nine recovery outcomes."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


PANELS = ("cross", "self")
STUDY_ARMS = ("vina", "pool_ranker", "with_history", "choice", "selector_shift", "choice_shift", "history_shift")
BASE_ARMS = ("default", "thorough_fitted", "vina", "raw_native", "pool_ranker")
ARMS = (*STUDY_ARMS, "default", "thorough_fitted", "raw_native")
METRICS = ("geom", "valid", "joint26", "joint8", "joint120")
OUTCOMES = tuple(f"{metric}_{rank}" for metric in METRICS for rank in ("first", "top9"))
WEIGHTINGS = ("case_weighted", "reference_group_weighted")
HISTORY = ("history_unknown", "no_qualifying_history", "with_prior_below_0p40", "with_prior_at_least_0p40")
SUBSETS = ("all", "without_disclosed_fixtures", "no_pb115_receptor_overlap", "frozen_primary_common_vina",
           *HISTORY, "with_qualifying_history")
POPULATIONS = ("all_intended", "common_success", "pairwise_common")
FIELDS = ("case", "panel", "group", "cluster", "arm", "status", "common_status", "fixture", "no_pb115",
          "frozen_common_vina", "history_stratum", *OUTCOMES)
DEFAULT_DRAWS = 10_000
DEFAULT_SEED = 6206
_LABEL = re.compile(r"[A-Za-z0-9_.:|+-]+\Z")
_STATUS = re.compile(r"[a-z][a-z0-9_]*\Z")


@dataclass
class Case:
    group: str
    cluster: str
    common_status: str
    fixture: bool
    no_pb115: bool
    frozen_common_vina: bool
    history_stratum: str
    arms: dict[str, tuple[str, bytes]] = field(default_factory=dict)

    def identity(self):
        return (self.group, self.cluster, self.common_status, self.fixture, self.no_pb115,
                self.frozen_common_vina, self.history_stratum)


def read_table(stream):
    """Read and validate a tidy table carrying explicit failure rows."""
    reader = csv.DictReader(stream, strict=True)
    if reader.fieldnames != list(FIELDS):
        raise ValueError("Unexpected refinement table columns or column order")
    panels = defaultdict(dict)
    clusters = {}
    for row in reader:
        line = f"Line {reader.line_num}"
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{line} has the wrong number of fields")
        case, panel, group, cluster, arm = (row[name] for name in ("case", "panel", "group", "cluster", "arm"))
        status, common = row["status"], row["common_status"]
        history = row["history_stratum"]
        bits = tuple(row[name] for name in ("fixture", "no_pb115", "frozen_common_vina"))
        if (panel not in PANELS or not case.startswith(panel + "-")
                or not all(_LABEL.fullmatch(label) for label in (case, group, cluster, arm))
                or not _STATUS.fullmatch(status) or not _STATUS.fullmatch(common)
                or history not in HISTORY or any(bit not in ("0", "1") for bit in bits)):
            raise ValueError(f"{line} has invalid identifiers, statuses or stratum labels")
        values = tuple(row[name] for name in OUTCOMES)
        if any(value not in ("0", "1") for value in values):
            raise ValueError(f"{line} requires binary outcomes")
        outcomes = bytes(map(int, values))
        if status != "ok" and any(outcomes):
            raise ValueError(f"{line} credits a failed prediction")
        if any(first > top9 for first, top9 in zip(outcomes[::2], outcomes[1::2])):
            raise ValueError(f"{line} has a first-pose outcome above its top-nine outcome")
        for geom, valid, joint26, joint8, joint120 in (outcomes[::2], outcomes[1::2]):
            if not joint8 <= joint120 <= joint26 <= min(geom, valid):
                raise ValueError(f"{line} violates the joint endpoint hierarchy")
        if outcomes[4] != (outcomes[0] & outcomes[2]):
            raise ValueError(f"{line} has inconsistent first-pose joint26 recovery")
        identity = (group, cluster, common, *(bit == "1" for bit in bits), history)
        observed = panels[panel].setdefault(case, Case(*identity))
        if observed.identity() != identity or arm in observed.arms:
            raise ValueError(f"{line} has conflicting case metadata or a repeated arm")
        if clusters.setdefault((panel, group), cluster) != cluster:
            raise ValueError(f"{line} puts a receptor group in multiple dependency clusters")
        observed.arms[arm] = (status, outcomes)
    for panel, cases in panels.items():
        roster = next(iter(cases.values())).arms.keys()
        for name, case in cases.items():
            if case.arms.keys() != roster:
                raise ValueError(f"{name} has an incomplete arm roster in {panel}")
            if set(BASE_ARMS) <= roster:
                expected = case.common_status == "ok" and all(case.arms[arm][0] == "ok" for arm in BASE_ARMS)
                if case.frozen_common_vina != expected:
                    raise ValueError(f"{name} has inconsistent original five-arm matching")
    if not panels:
        raise ValueError("Empty refinement table")
    return dict(panels)


def load_table(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return read_table(stream)


def population(cases, subset, sampling, candidate=None, reference=None):
    """Select a registered stratum and availability policy."""
    if subset not in SUBSETS or sampling not in POPULATIONS:
        raise ValueError("Unknown stratum or population")
    selected = []
    for case in cases.values():
        if subset == "without_disclosed_fixtures" and case.fixture:
            continue
        if subset == "no_pb115_receptor_overlap" and not case.no_pb115:
            continue
        if subset == "frozen_primary_common_vina" and not case.frozen_common_vina:
            continue
        if subset in HISTORY and case.history_stratum != subset:
            continue
        if subset == "with_qualifying_history" and case.history_stratum not in HISTORY[2:]:
            continue
        if sampling == "common_success" and any(case.arms[arm][0] != "ok" for arm in STUDY_ARMS):
            continue
        if sampling == "pairwise_common" and any(case.arms[arm][0] != "ok" for arm in (candidate, reference)):
            continue
        selected.append(case)
    return selected


def _cluster_intervals(numerators, denominators, draws, seed):
    clusters = denominators.shape[0]
    if clusters < 2:
        return None
    endpoints = numerators.shape[-1]
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, 2, endpoints))
    block_size = max(1, 262_144 // (clusters * endpoints))
    for start in range(0, draws, block_size):
        block = samples[start:start + block_size]
        indices = rng.integers(clusters, size=(len(block), clusters))
        for w in range(2):
            numerator = numerators[indices, w].sum(axis=1)
            denominator = denominators[indices, w].sum(axis=1)
            block[:, w] = 100. * numerator / denominator[:, None]
    return np.quantile(samples, [.025, .975], axis=0)


def compare(cases, candidate, reference, *, subset="all", sampling="all_intended",
            draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    """Compare matched arms using the original whole dependency-cluster draws."""
    if not cases or candidate == reference or draws < 1 or seed < 0:
        raise ValueError("Expected a panel, distinct arms, positive draws and a nonnegative seed")
    roster = next(iter(cases.values())).arms.keys()
    required = {candidate, reference, *(STUDY_ARMS if sampling == "common_success" else ())}
    if missing := required - roster:
        raise ValueError("Unknown arms " + ", ".join(sorted(missing)))
    selected = population(cases, subset, sampling, candidate, reference)
    v = np.asarray([[tuple(case.arms[name][1]) for name in (candidate, reference)]
                    for case in selected], dtype=np.int64).reshape(-1, 2, len(OUTCOMES))
    delta = v[:, 0] - v[:, 1]
    _, first, group_ids, group_sizes = np.unique(
        [case.group for case in selected], return_index=True, return_inverse=True, return_counts=True)
    _, cluster_ids, cluster_sizes = np.unique(
        [case.cluster for case in selected], return_inverse=True, return_counts=True)
    group_clusters = cluster_ids[first]
    group_totals = np.zeros((len(group_sizes), 2, len(OUTCOMES)), dtype=np.int64)
    np.add.at(group_totals, group_ids, v)
    group_delta = group_totals[:, 0] - group_totals[:, 1]
    totals = np.zeros((len(cluster_sizes), 2, len(OUTCOMES)))
    np.add.at(totals[:, 0], cluster_ids, delta)
    np.add.at(totals[:, 1], group_clusters, group_delta / group_sizes[:, None])
    counts = np.column_stack((cluster_sizes, np.bincount(group_clusters, minlength=len(cluster_sizes))))
    intervals = _cluster_intervals(totals, counts, draws, seed)
    hits = v.sum(axis=0)
    rates = ((100. * hits / len(selected), 100. * (group_totals / group_sizes[:, None, None]).mean(axis=0))
             if selected else None)

    endpoints = {}
    for j, name in enumerate(OUTCOMES):
        result = dict(candidate_successes=int(hits[0, j]), reference_successes=int(hits[1, j]),
                      gains=int(np.count_nonzero(delta[:, j] > 0)), losses=int(np.count_nonzero(delta[:, j] < 0)),
                      reference_group_gains=int(np.count_nonzero(group_delta[:, j] > 0)),
                      reference_group_losses=int(np.count_nonzero(group_delta[:, j] < 0)))
        for w, weight in enumerate(WEIGHTINGS):
            result[weight] = dict(
                candidate_pct=float(rates[w][0, j]) if rates else None,
                reference_pct=float(rates[w][1, j]) if rates else None,
                delta_pp=float(100. * totals[:, w, j].sum() / counts[:, w].sum()) if selected else None,
                ci95_pp=intervals[:, w, j].tolist() if intervals is not None else None,
            )
        endpoints[name] = result
    return dict(candidate=candidate, reference=reference, subset=subset, population=sampling, draws=draws, seed=seed,
                cases=len(selected), reference_receptor_groups=len(group_sizes), dependency_clusters=len(cluster_sizes),
                endpoints=endpoints)


def _same(expected, observed):
    if isinstance(expected, dict):
        return expected.keys() == observed.keys() and all(_same(expected[k], observed[k]) for k in expected)
    if isinstance(expected, list):
        return len(expected) == len(observed) and all(_same(a, b) for a, b in zip(expected, observed))
    if isinstance(expected, float):
        return isinstance(observed, (float, int)) and math.isclose(expected, observed, abs_tol=1.e-10)
    return expected == observed


def check(table, receipt_path):
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    with table.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    if checksum != receipt["table_sha256"]:
        raise ValueError("Refinement table digest differs from the receipt")
    panels = load_table(table)
    roster = {arm for cases in panels.values() for case in cases.values() for arm in case.arms}
    panel_sizes = {panel: len(cases) for panel, cases in panels.items()}
    if panel_sizes != receipt["panel_sizes"] or roster != set(ARMS):
        raise ValueError("Refinement panel or arm inventory differs from the receipt")
    matched = {panel: sum(case.frozen_common_vina for case in cases.values()) for panel, cases in panels.items()}
    if matched != receipt["frozen_common_vina_sizes"]:
        raise ValueError("Original comparator cohort sizes differ from the receipt")
    for claim in receipt["comparisons"]:
        expected = claim["result"]
        actual = compare(panels[claim["panel"]], expected["candidate"], expected["reference"],
                         subset=expected["subset"], sampling=expected["population"],
                         draws=expected["draws"], seed=expected["seed"])
        if not _same(expected, actual):
            raise ValueError(f"Recomputed contrast differs from the receipt for {claim['name']}")
    return dict(panel_sizes=panel_sizes, frozen_common_vina_sizes=matched, checked_comparisons=len(receipt["comparisons"]))


def main(argv=None):
    default_table = Path(__file__).with_name("refinement.csv.gz")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("check", help="Verify the released table, roster and contrasts")
    verify.add_argument("--table", type=Path, default=default_table)
    verify.add_argument("--receipt", type=Path, default=default_table.with_name("receipt.json"))
    contrast = commands.add_parser("compare", help="Calculate a paired contrast")
    contrast.add_argument("candidate")
    contrast.add_argument("reference")
    contrast.add_argument("--table", type=Path, default=default_table)
    contrast.add_argument("--panel", choices=PANELS, default="cross")
    contrast.add_argument("--subset", choices=SUBSETS, default="all")
    contrast.add_argument("--population", choices=POPULATIONS, default="all_intended")
    contrast.add_argument("--metric", choices=(*METRICS, "all"), default="joint26")
    contrast.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    contrast.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            result = check(args.table, args.receipt)
        else:
            panels = load_table(args.table)
            result = compare(panels[args.panel], args.candidate, args.reference, subset=args.subset,
                             sampling=args.population, draws=args.draws, seed=args.seed)
            result["panel"] = args.panel
            if args.metric != "all":
                result["endpoints"] = {key: value for key, value in result["endpoints"].items()
                                       if key in (f"{args.metric}_first", f"{args.metric}_top9")}
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
