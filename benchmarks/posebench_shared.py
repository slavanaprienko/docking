"""Summarize exact shared outputs in published PoseBench run-1 unrelaxed CSVs."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

DATASETS = {"astex": "astex_diverse", "posebusters": "posebusters_benchmark", "dockgen": "dockgen"}
METHODS = {
    "vina_p2rank": ("Vina", "vina_p2rank", "outputs"),
    "diffdock": ("DiffDock", "diffdock", "output"),
    "rfaa": ("RoseTTAFold-All-Atom", "rfaa", "outputs"),
}


def load_outputs(path):
    """Index rows by the published mol_id and retain unaligned RMSD and crystal InChI."""
    outputs = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"mol_id", "rmsd", "inchi_crystal"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Missing columns in {path.parent.name}/{path.name}")
        for row in reader:
            key = row["mol_id"]
            if not key or key != key.strip() or key in outputs:
                raise ValueError(f"Empty, padded or duplicate mol_id {key!r} in {path.parent.name}")
            raw_rmsd = row["rmsd"].strip()
            rmsd = float(raw_rmsd) if raw_rmsd else math.nan
            if math.isinf(rmsd) or rmsd < 0:
                raise ValueError(f"Invalid RMSD for {key} in {path.parent.name}")
            outputs[key] = (rmsd if math.isfinite(rmsd) else None, row["inchi_crystal"].strip())
    return outputs


def summarize(outputs, keys):
    valid = [outputs[key][0] for key in keys if outputs[key][0] is not None]
    hits = sum(value < 2 for value in valid)
    return {
        "keys": len(keys),
        "numeric_rmsd": len(valid),
        "rmsd_below_2": hits,
        "percent_below_2": 100 * hits / len(keys) if keys else None,
    }


def evaluate(root):
    """Treat blanks as misses on shared IDs and report a numeric-only sensitivity."""
    result = {}
    for dataset, folder in DATASETS.items():
        outputs, fingerprints = {}, {}
        for method, (fork, prefix, suffix) in METHODS.items():
            relative = Path(fork) / "inference" / f"{prefix}_{folder}_{suffix}_1" / "bust_results.csv"
            path = root / relative
            outputs[method] = load_outputs(path)
            fingerprints[method] = {"file": relative.as_posix(),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        shared = set.intersection(*(set(rows) for rows in outputs.values()))
        observed = set.union(*(set(rows) for rows in outputs.values()))
        mismatches = []
        for key in sorted(shared):
            references = {rows[key][1] for rows in outputs.values()}
            if len(references) != 1 or not all(references):
                mismatches.append(key)
        if mismatches:
            raise ValueError(f"{dataset}: crystal InChI mismatch or blank for {', '.join(mismatches)}")
        numeric = {key for key in shared if all(rows[key][0] is not None for rows in outputs.values())}
        result[dataset] = {
            "observed_union_keys": len(observed),
            "shared_keys": sorted(shared),
            "exact_matching_crystal_inchi": len(shared),
            "shared_keys_with_missing_rmsd": sorted(shared - numeric),
            "methods": {
                method: {
                    "input": fingerprints[method],
                    "original": summarize(rows, rows),
                    "original_coverage_percent_of_observed_union": 100 * len(rows) / len(observed)
                    if observed else None,
                    "shared": summarize(rows, shared),
                    "shared_numeric_only": summarize(rows, numeric),
                }
                for method, rows in outputs.items()
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("build/benchmark-data/comparison/forks"),
        help="Directory containing the three local published prediction forks",
    )
    args = parser.parse_args()
    report = {
        "scope": "Published PoseBench run 1 unrelaxed outputs, conditional on common mol_id keys",
        "criterion": "Unaligned RMSD strictly below 2 angstrom; blank RMSD does not count as a hit",
        "datasets": evaluate(args.root),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
