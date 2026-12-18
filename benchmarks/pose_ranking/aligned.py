"""Compare paired first-pose outcomes with a shared whole-cluster bootstrap."""

import argparse
import csv
from dataclasses import dataclass
import gzip
import json
from numbers import Integral
from pathlib import Path
import zlib

import numpy as np


ENDPOINTS = ("geometry", "joint")
WEIGHTINGS = ("case_weighted", "reference_group_weighted")
IDENTIFIERS = ("case", "panel", "group", "cluster", "arm")
FIELDS = (*IDENTIFIERS, *ENDPOINTS)
DEFAULT_DRAWS = 10_000
DEFAULT_SEED = 6206
MAX_DRAW_CELLS = 131_072


@dataclass(frozen=True)
class Panel:
    """Matched outcomes indexed by (case, arm, endpoint)."""

    name: str
    cases: tuple[str, ...]
    arms: tuple[str, ...]
    groups: tuple[str, ...]
    clusters: tuple[str, ...]
    outcomes: np.ndarray


def read_panel(stream, requested):
    """Validate all CSV rows and return the requested panel in sorted case and arm order."""
    reader = csv.DictReader(stream, strict=True)
    columns = reader.fieldnames or []
    invalid = [name for name in FIELDS if columns.count(name) != 1]
    if invalid:
        raise ValueError("Expected exactly one column for each of " + ", ".join(invalid))
    panels, group_clusters = {}, {}
    for row in reader:
        line = f"Line {reader.line_num}"
        ids = [row[name] for name in IDENTIFIERS]
        if any(not item or item != item.strip() for item in ids):
            raise ValueError(f"{line} requires nonempty identifiers without surrounding whitespace")
        case, panel, group, cluster, arm = ids
        values = (row["geometry"], row["joint"])
        if values not in (("0", "0"), ("1", "0"), ("1", "1")):
            raise ValueError(f"{line} requires binary outcomes with joint no greater than geometry")
        if group_clusters.setdefault((panel, group), cluster) != cluster:
            raise ValueError(f"{line} places group {group!r} in multiple dependency clusters")
        cases = panels.setdefault(panel, {})
        prior_group, prior_cluster, arms = cases.setdefault(case, (group, cluster, {}))
        if (prior_group, prior_cluster) != (group, cluster):
            raise ValueError(f"{line} gives case {case!r} inconsistent groups or clusters")
        if arm in arms:
            raise ValueError(f"{line} repeats panel {panel!r}, case {case!r}, arm {arm!r}")
        arms[arm] = tuple(map(int, values))

    for panel, cases in panels.items():
        roster = next(iter(cases.values()))[2].keys()
        for case, (_, _, arms) in cases.items():
            if arms.keys() != roster:
                raise ValueError(f"Case {case!r} has an inconsistent arm roster in panel {panel!r}")
    if requested not in panels:
        raise ValueError(f"Unknown or empty panel {requested!r}")

    cases = panels[requested]
    names = tuple(sorted(cases))
    groups, clusters, rows = zip(*(cases[name] for name in names))
    arms = tuple(sorted(rows[0]))
    outcomes = np.asarray([[row[arm] for arm in arms] for row in rows], dtype=np.int8)
    return Panel(requested, names, arms, groups, clusters, outcomes)


def _bootstrap(numerators, denominators, draws, seed):
    """Return percent rates in (draw, weighting, arm, endpoint) order."""
    n_clusters = len(numerators)
    if n_clusters < 2:
        return None
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, *numerators.shape[1:]), dtype=float)
    flat = numerators.reshape(n_clusters, -1)
    batch_size = max(1, MAX_DRAW_CELLS // max(n_clusters, flat.shape[1]))
    for start in range(0, draws, batch_size):
        block = samples[start:start + batch_size]
        indices = rng.integers(n_clusters, size=(len(block), n_clusters))
        counts = np.zeros(indices.shape, dtype=float)
        np.add.at(counts, (np.arange(len(block))[:, None], indices), 1)
        above = (counts @ flat).reshape(block.shape)
        below = counts @ denominators
        above *= 100
        np.divide(above, below[:, :, None, None], out=block)
    return samples


def _references(references, arms):
    try:
        names = (references,) if isinstance(references, str) else tuple(references)
    except TypeError as error:
        raise ValueError("Expected at least one distinct reference arm name") from error
    if not names or any(not isinstance(name, str) for name in names) or len(set(names)) != len(names):
        raise ValueError("Expected at least one distinct reference arm name")
    missing = set(names).difference(arms)
    if missing:
        raise ValueError("Unknown reference arms " + ", ".join(sorted(missing)))
    return names


def summarize(panel, references, *, draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    """Summarize successes, percent rates and paired percentage-point differences.

    Pass a panel returned by read_panel and one or more reference arm names.
    Draw whole dependency clusters with replacement from sorted cluster IDs.
    Each draw is shared across both endpoints, weightings and all contrasts.
    Equal-group rates weight each group mean equally in the resampled panel.
    """
    references = _references(references, panel.arms)
    if (isinstance(draws, (bool, np.bool_)) or not isinstance(draws, Integral) or draws < 1
            or isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0):
        raise ValueError("Expected positive integer draws and a nonnegative integer seed")
    outcomes = panel.outcomes
    _, first, group_ids, group_sizes = np.unique(panel.groups, return_index=True, return_inverse=True, return_counts=True)
    _, cluster_ids, cluster_sizes = np.unique(panel.clusters, return_inverse=True, return_counts=True)
    group_clusters = cluster_ids[first]
    if not np.array_equal(group_clusters[group_ids], cluster_ids):
        raise ValueError("A group crosses dependency clusters")
    n_groups, n_clusters = len(group_sizes), len(cluster_sizes)
    group_totals = np.zeros((n_groups, *outcomes.shape[1:]), dtype=np.int64)
    np.add.at(group_totals, group_ids, outcomes)

    numerators = np.zeros((n_clusters, len(WEIGHTINGS), *outcomes.shape[1:]), dtype=float)
    np.add.at(numerators[:, 0], cluster_ids, outcomes)
    np.add.at(numerators[:, 1], group_clusters, group_totals / group_sizes[:, None, None])
    groups_per_cluster = np.bincount(group_clusters, minlength=n_clusters)
    denominators = np.column_stack((cluster_sizes, groups_per_cluster)).astype(float)
    samples = _bootstrap(numerators, denominators, int(draws), int(seed))
    differences = np.empty_like(samples) if samples is not None else None
    rate = 100 * numerators.sum(axis=0) / denominators.sum(axis=0)[:, None, None]
    hits = outcomes.sum(axis=0)
    arm_summary = {
        name: {endpoint: {"successes": int(hits[i, j]), "case_weighted_pct": float(rate[0, i, j]),
                          "reference_group_weighted_pct": float(rate[1, i, j])}
               for j, endpoint in enumerate(ENDPOINTS)}
        for i, name in enumerate(panel.arms)
    }

    paired = {}
    for reference in references:
        ref = panel.arms.index(reference)
        case_delta = outcomes - outcomes[:, ref:ref + 1]
        group_delta = group_totals - group_totals[:, ref:ref + 1]
        gains, losses = (case_delta > 0).sum(axis=0), (case_delta < 0).sum(axis=0)
        group_gains, group_losses = (group_delta > 0).sum(axis=0), (group_delta < 0).sum(axis=0)
        limits = None
        if differences is not None:
            np.subtract(samples, samples[:, :, ref:ref + 1], out=differences)
            limits = np.quantile(differences, [.025, .975], axis=0, overwrite_input=True)
        estimates = paired[reference] = {}
        for i, arm in enumerate(panel.arms):
            if arm == reference:
                continue
            estimates[arm] = {}
            for j, endpoint in enumerate(ENDPOINTS):
                stats = estimates[arm][endpoint] = {
                    "gains": int(gains[i, j]), "losses": int(losses[i, j]),
                    "reference_group_gains": int(group_gains[i, j]),
                    "reference_group_losses": int(group_losses[i, j]),
                }
                for w, name in enumerate(WEIGHTINGS):
                    stats[name] = {"delta_pp": float(rate[w, i, j] - rate[w, ref, j]),
                                   "ci95_pp": limits[:, w, i, j].tolist() if limits is not None else None}
    return {"panel": panel.name, "cases": len(panel.cases), "reference_receptor_groups": n_groups,
            "dependency_clusters": n_clusters, "draws": int(draws), "seed": int(seed),
            "references": list(references), "arms": arm_summary, "paired": paired}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Required CSV columns are " + ", ".join(FIELDS) + ".",
    )
    parser.add_argument("input", type=Path, help="Tidy first-pose outcomes in a CSV or CSV.gz file")
    parser.add_argument("--panel", required=True, help="Name of the panel to report")
    parser.add_argument("--reference", action="append", required=True, metavar="ARM",
                        help="Reference arm name. Repeat to report additional references.")
    args = parser.parse_args(argv)
    try:
        options = {"encoding": "utf-8-sig", "newline": ""}
        stream = (gzip.open(args.input, "rt", **options) if args.input.suffix.lower() == ".gz"
                  else args.input.open(**options))
        with stream:
            panel = read_panel(stream, args.panel)
        report = summarize(panel, args.reference)
    except (OSError, EOFError, zlib.error, csv.Error, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
