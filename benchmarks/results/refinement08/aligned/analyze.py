"""Verify or analyze new aligned first-pose outcomes against the public base table."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np


VARIANTS = ("choice_shift", "history_shift")
PANELS = ("cross", "self")
SUBSETS = ("matched", "without_fixtures", "novel_receptors")
ENDPOINTS = ("geometry", "joint")
WEIGHTINGS = ("case_weighted", "reference_group_weighted")
BASE_FIELDS = ("case", "panel", "group", "cluster", "arm", *ENDPOINTS)
DELTA_FIELDS = (*BASE_FIELDS, "status", "fixture", "no_pb115")
DEFAULT_DRAWS = 10_000
DEFAULT_SEED = 6206
_LABEL = re.compile(r"[A-Za-z0-9_.:|+-]+\Z")
_STATUS = re.compile(r"[a-z][a-z0-9_]*\Z")
_PUBLIC_BASE = Path("benchmarks/results/external07/aligned.csv.gz")


@dataclass
class Case:
    group: str
    cluster: str
    arms: dict[str, tuple[int, int]] = field(default_factory=dict)
    metadata: tuple[bool, bool] | None = None
    statuses: dict[str, str] = field(default_factory=dict)


def _reader(stream, columns):
    reader = csv.DictReader(stream, strict=True)
    if reader.fieldnames != list(columns):
        raise ValueError("Unexpected aligned table column layout")
    for row in reader:
        line = f"Line {reader.line_num}"
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{line} has the wrong number of fields")
        case, panel, group, cluster, arm = (row[name] for name in BASE_FIELDS[:5])
        if (panel not in PANELS or not case.startswith(panel + "-")
                or not all(_LABEL.fullmatch(v) for v in (case, group, cluster, arm))):
            raise ValueError(f"{line} has invalid case, panel, group, cluster or arm")
        bits = tuple(row[name] for name in ENDPOINTS)
        if bits not in (("0", "0"), ("1", "0"), ("1", "1")):
            raise ValueError(f"{line} requires binary outcomes with joint no greater than geometry")
        yield line, row, case, panel, group, cluster, arm, tuple(map(int, bits))


def read_tables(base_stream, delta_stream):
    """Strictly join the new outcomes to the published case and receptor identities."""
    panels = defaultdict(dict)
    group_clusters = {}
    for line, _, case, panel, group, cluster, arm, outcomes in _reader(base_stream, BASE_FIELDS):
        observed = panels[panel].setdefault(case, Case(group, cluster))
        if (observed.group, observed.cluster) != (group, cluster) or arm in observed.arms:
            raise ValueError(f"{line} has a duplicate or inconsistent published case/arm")
        if group_clusters.setdefault((panel, group), cluster) != cluster:
            raise ValueError(f"{line} puts a receptor group in multiple dependency clusters")
        if arm in VARIANTS:
            raise ValueError(f"{line} gives a new variant in the published base table")
        observed.arms[arm] = outcomes
    if not panels:
        raise ValueError("Empty published aligned table")
    for panel, cases in panels.items():
        roster = next(iter(cases.values())).arms.keys()
        if any(case.arms.keys() != roster for case in cases.values()):
            raise ValueError(f"Inconsistent published arm roster for {panel}")

    for line, row, case, panel, group, cluster, arm, outcomes in _reader(delta_stream, DELTA_FIELDS):
        observed = panels.get(panel, {}).get(case)
        status = row["status"]
        if (not observed or (observed.group, observed.cluster) != (group, cluster)
                or arm not in VARIANTS or arm in observed.arms):
            raise ValueError(f"{line} has a duplicate, unmatched or inconsistent new case/arm")
        if not _STATUS.fullmatch(status) or (status != "ok" and any(outcomes)):
            raise ValueError(f"{line} has an invalid status or credits a failed prediction")
        flags = (row["fixture"], row["no_pb115"])
        if any(flag not in ("0", "1") for flag in flags):
            raise ValueError(f"{line} requires binary subset flags")
        metadata = tuple(flag == "1" for flag in flags)
        if observed.metadata is not None and observed.metadata != metadata:
            raise ValueError(f"{line} disagrees on case subset membership")
        observed.metadata = metadata
        observed.arms[arm] = outcomes
        observed.statuses[arm] = status
    for cases in panels.values():
        for name, case in cases.items():
            if case.statuses.keys() != set(VARIANTS):
                raise ValueError(f"Missing a new variant outcome for {name}")
    return dict(panels)


def select(cases, subset):
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}")
    if subset == "matched":
        return cases
    index, wanted = (0, False) if subset == "without_fixtures" else (1, True)
    return {name: case for name, case in cases.items() if case.metadata[index] == wanted}


@dataclass(frozen=True)
class Summary:
    names: tuple[str, ...]
    votes: np.ndarray
    group_votes: np.ndarray
    rates: np.ndarray
    samples: np.ndarray | None
    n_groups: int
    n_clusters: int

    def arm(self, name):
        j = self.names.index(name)
        return {endpoint: dict(successes=int(self.votes[:, j, e].sum()),
                               case_weighted_pct=float(self.rates[0, j, e]),
                               reference_group_weighted_pct=float(self.rates[1, j, e]))
                for e, endpoint in enumerate(ENDPOINTS)}

    def contrast(self, candidate, reference):
        if candidate == reference:
            raise ValueError("A paired contrast needs two distinct arms")
        i, j = self.names.index(candidate), self.names.index(reference)
        changes = self.votes[:, i] - self.votes[:, j]
        group_changes = self.group_votes[:, i] - self.group_votes[:, j]
        intervals = (np.quantile(self.samples[:, :, i] - self.samples[:, :, j], [.025, .975], axis=0)
                     if self.samples is not None else None)
        estimates = {}
        for e, endpoint in enumerate(ENDPOINTS):
            result = dict(gains=int(np.count_nonzero(changes[:, e] > 0)),
                          losses=int(np.count_nonzero(changes[:, e] < 0)),
                          reference_group_gains=int(np.count_nonzero(group_changes[:, e] > 0)),
                          reference_group_losses=int(np.count_nonzero(group_changes[:, e] < 0)))
            for w, weight in enumerate(WEIGHTINGS):
                result[weight] = dict(delta_pp=float(self.rates[w, i, e] - self.rates[w, j, e]),
                                      ci95_pp=None if intervals is None else intervals[:, w, e].tolist())
            estimates[endpoint] = result
        return estimates


def summarize(cases, arms, *, draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    """Resample whole dependency clusters with both weightings on shared draws."""
    if not cases or draws < 1 or seed < 0:
        raise ValueError("Expected a nonempty cohort, positive draws and a nonnegative seed")
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("Expected distinct arms")
    if missing := set(arms) - next(iter(cases.values())).arms.keys():
        raise ValueError("Unknown arms " + ", ".join(sorted(missing)))
    order = [cases[name] for name in sorted(cases)]
    votes = np.asarray([[case.arms[arm] for arm in arms] for case in order], dtype=np.int8)
    _, first, group_ids, group_sizes = np.unique([case.group for case in order], return_index=True,
                                               return_inverse=True, return_counts=True)
    _, cluster_ids, cluster_sizes = np.unique([case.cluster for case in order], return_inverse=True, return_counts=True)
    group_clusters = cluster_ids[first]
    if not np.array_equal(group_clusters[group_ids], cluster_ids):
        raise ValueError("A receptor group crosses dependency clusters")
    group_votes = np.zeros((len(group_sizes), *votes.shape[1:]), dtype=np.int64)
    np.add.at(group_votes, group_ids, votes)
    numerators = np.zeros((len(cluster_sizes), 2, *votes.shape[1:]), dtype=float)
    np.add.at(numerators[:, 0], cluster_ids, votes)
    np.add.at(numerators[:, 1], group_clusters, group_votes / group_sizes[:, None, None])
    denominators = np.column_stack((cluster_sizes, np.bincount(group_clusters, minlength=len(cluster_sizes))))
    rates = 100. * numerators.sum(axis=0) / denominators.sum(axis=0)[:, None, None]
    samples = None
    clusters = len(cluster_sizes)
    if clusters >= 2:
        rng = np.random.default_rng(seed)
        samples = np.empty((draws, *numerators.shape[1:]))
        flat = numerators.reshape(clusters, -1)
        block_size = max(1, 131_072 // max(clusters, flat.shape[1]))
        for start in range(0, draws, block_size):
            block = samples[start:start + block_size]
            indices = rng.integers(clusters, size=(len(block), clusters))
            counts = np.zeros(indices.shape)
            np.add.at(counts, (np.arange(len(block))[:, None], indices), 1)
            numerator = (counts @ flat).reshape(block.shape)
            denominator = counts @ denominators
            block[:] = 100. * numerator / denominator[:, :, None, None]
    return Summary(arms, votes, group_votes, rates, samples, len(group_sizes), clusters)


def comparison(cases, candidate, reference, *, subset="matched", draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    selected = select(cases, subset)
    result = summarize(selected, (candidate, reference), draws=draws, seed=seed)
    return dict(candidate=candidate, reference=reference, subset=subset, cases=len(selected),
                reference_receptor_groups=result.n_groups, dependency_clusters=result.n_clusters,
                draws=draws, seed=seed, candidate_rates=result.arm(candidate), reference_rates=result.arm(reference),
                paired=result.contrast(candidate, reference))


def locate_base(explicit=None, *, directory=None):
    if explicit is not None:
        return Path(explicit)
    directory = (Path(__file__).resolve().parent if directory is None else Path(directory).resolve())
    for ancestor in (directory, *directory.parents):
        candidate = ancestor / _PUBLIC_BASE
        if candidate.is_file():
            return candidate
    raise ValueError("Supply --base with the public external07 aligned.csv.gz")


def _verified(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Digest mismatch for {path.name}")


def load(base, delta, receipt_path):
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    _verified(base, receipt["public_table_sha256"])
    _verified(delta, receipt["delta_sha256"])
    with gzip.open(base, "rt", encoding="utf-8", newline="") as b, gzip.open(delta, "rt", encoding="utf-8", newline="") as d:
        panels = read_tables(b, d)
    sizes = {panel: len(cases) for panel, cases in panels.items()}
    stocks = {panel: len(next(iter(cases.values())).arms) - len(VARIANTS) for panel, cases in panels.items()}
    if sizes != receipt["matched"] or stocks != {panel: receipt["published_and_local_base_arms"] for panel in panels}:
        raise ValueError("Matched panel sizes or prior arm roster differ from the receipt")
    return panels, receipt


def _same(expected, actual):
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(_same(expected[key], actual[key]) for key in expected)
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(_same(a, b) for a, b in zip(expected, actual))
    if isinstance(expected, float):
        return isinstance(actual, (float, int)) and math.isclose(expected, actual, abs_tol=1.e-10)
    return expected == actual


def check(panels, receipt):
    for claim in receipt["comparisons"]:
        expected = claim["result"]
        actual = comparison(panels[claim["panel"]], expected["candidate"], expected["reference"],
                            subset=expected["subset"], draws=expected["draws"], seed=expected["seed"])
        if not _same(expected, actual):
            raise ValueError(f"Recomputed aligned comparison differs for {claim['name']}")
    return dict(matched=receipt["matched"], delta_rows=2 * sum(receipt["matched"].values()),
                comparisons_checked=len(receipt["comparisons"]),
                statuses={panel: {arm: dict(Counter(case.statuses[arm] for case in cases.values()))
                                  for arm in VARIANTS} for panel, cases in panels.items()})


def main(argv=None):
    home = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("check", help="Verify the base, delta, case match and stored contrasts")
    compare = commands.add_parser("compare", help="Calculate one paired comparison")
    for command in (verify, compare):
        command.add_argument("--base", type=Path, help="Override the path to the public external07 aligned.csv.gz")
        command.add_argument("--delta", type=Path, default=home / "refinement-aligned.csv.gz")
        command.add_argument("--receipt", type=Path, default=home / "receipt.json")
    compare.add_argument("candidate")
    compare.add_argument("reference")
    compare.add_argument("--panel", choices=PANELS, default="cross")
    compare.add_argument("--subset", choices=SUBSETS, default="matched")
    compare.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    compare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    try:
        panels, receipt = load(locate_base(args.base), args.delta, args.receipt)
        if args.command == "check":
            result = check(panels, receipt)
        else:
            result = comparison(panels[args.panel], args.candidate, args.reference,
                                subset=args.subset, draws=args.draws, seed=args.seed)
            result["panel"] = args.panel
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
