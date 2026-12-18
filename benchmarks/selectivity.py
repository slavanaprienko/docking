"""Rank complete compound-by-target lower-is-better energy matrices."""

import argparse
import csv
from fractions import Fraction
import hashlib
from pathlib import Path
import sys

import numpy as np

METHODS = ("raw", "percentile_margin", "mean_margin", "median_margin")
TIE_NAMESPACE = "fixed-dock-selectivity-v06"


def _validate_names(names, label):
    if any(not name.strip() for name in names):
        raise ValueError(f"Empty {label}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {label}")


def read_matrix(path):
    """Read a TSV whose first column is the compound ID and whose remaining headers are targets."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        header = [field.strip() for field in next(reader, [])]
        if len(header) < 3:
            raise ValueError("Expected a compound ID column and at least two target columns")
        _validate_names(header, "column header")
        compound_ids, cells = [], []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Line {reader.line_num}: expected {len(header)} columns")
            compound_ids.append(row[0].strip())
            try:
                cells.append([float(value) for value in row[1:]])
            except ValueError as error:
                raise ValueError(f"Line {reader.line_num}: energy must be numeric") from error
    if not compound_ids:
        raise ValueError("Expected at least one compound")
    _validate_names(compound_ids, "compound ID")
    energies = np.asarray(cells)
    if not np.isfinite(energies).all():
        raise ValueError("Every energy must be finite")
    return compound_ids, header[1:], energies


def _midrank_units(energies):
    order = np.argsort(energies, kind="stable")
    ordered = energies[order]
    starts = np.r_[0, 1 + np.flatnonzero(ordered[:-1] != ordered[1:])]
    stops = np.r_[starts[1:], len(order)]
    units = np.empty(len(order), dtype=np.int64)
    # Twice the one-based midrank minus one, before dividing by twice the cohort size.
    units[order] = np.repeat(starts + stops, stops - starts)
    return units


def _energy_margins(focal, other):
    with np.errstate(over="ignore", invalid="ignore"):
        mean = focal - other.mean(axis=1)
        median = focal - np.median(other, axis=1)
    if np.isfinite(mean).all() and np.isfinite(median).all():
        return mean, median

    # An intermediate sum or a margin can overflow even when all input cells are finite.
    exact_means, exact_medians = [], []
    for energy, controls in zip(focal, other):
        ordered = sorted(Fraction(float(value)) for value in controls)
        lower, upper = (len(ordered) - 1) // 2, len(ordered) // 2
        exact_focal = Fraction(float(energy))
        exact_means.append(exact_focal - sum(ordered) / len(ordered))
        exact_medians.append(exact_focal - (ordered[lower] + ordered[upper]) / 2)
    return np.asarray(exact_means, dtype=object), np.asarray(exact_medians, dtype=object)


def rank_targets(compound_ids, targets, energies):
    """Return compound IDs in rank order for each target and method.

    The percentile method subtracts the strongest off-target midpoint percentile
    from the focal target's midpoint percentile. Energy margins subtract the
    mean or median off-target energy from the focal energy. Lower values rank
    first. Tied percentile margins use focal energy, then all remaining ties
    use the stable SHA-256 order of target and compound ID.
    """
    if not len(compound_ids) or len(targets) < 2:
        raise ValueError("Expected at least one compound and two targets")
    _validate_names(compound_ids, "compound ID")
    _validate_names(targets, "target")
    energies = np.asarray(energies, dtype=float)
    if energies.shape != (len(compound_ids), len(targets)):
        raise ValueError("Energy matrix size does not match the compound and target counts")
    if not np.isfinite(energies).all():
        raise ValueError("Every energy must be finite")

    percentile_units = np.column_stack([_midrank_units(column) for column in energies.T])
    ordered = {}
    for index, target in enumerate(targets):
        raw = energies[:, index]
        off_target = np.arange(len(targets)) != index
        percentile_margin = percentile_units[:, index] - percentile_units[:, off_target].min(axis=1)
        mean_margin, median_margin = _energy_margins(raw, energies[:, off_target])
        tie = np.asarray([
            hashlib.sha256(f"{TIE_NAMESPACE}:{target}:{compound}".encode()).hexdigest()
            for compound in compound_ids
        ])
        by_method = {
            "raw": np.lexsort((tie, raw)),
            "percentile_margin": np.lexsort((tie, raw, percentile_margin)),
            "mean_margin": np.lexsort((tie, mean_margin)),
            "median_margin": np.lexsort((tie, median_margin)),
        }
        ordered[target] = {
            method: [compound_ids[position] for position in ranks] for method, ranks in by_method.items()
        }
    return ordered


def write_ranks(stream, ordered):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("target", "method", "rank", "compound_id"))
    for target, methods in ordered.items():
        for method in METHODS:
            writer.writerows((target, method, rank, compound)
                             for rank, compound in enumerate(methods[method], 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="Compound IDs followed by two or more target energy columns")
    parser.add_argument("--output", type=Path, help="Write ranks to this CSV, or omit for standard output")
    args = parser.parse_args()
    try:
        ordered = rank_targets(*read_matrix(args.matrix))
        if args.output is None:
            write_ranks(sys.stdout, ordered)
        else:
            with args.output.open("w", newline="", encoding="utf-8") as stream:
                write_ranks(stream, ordered)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"selectivity: {error}\n")


if __name__ == "__main__":
    main()
