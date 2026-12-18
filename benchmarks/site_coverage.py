#!/usr/bin/env python3
"""Compare predicted docking box coverage with observed pose recovery.

Usage: python benchmarks/site_coverage.py panel.json

The input JSON contains a shared ``box_size_A`` (cube edge length), optional
``box_tolerance_A`` (per face, default 0), optional ``rmsd_threshold_A``
(default 2), optional ``top_k`` (default 9), and a ``cases`` array. Each case
has a unique ``key``, a ``sites`` array of objects with ``rank`` and
``center_A``, a ``references_A`` array of complete heavy-atom coordinate
arrays, a ``candidate_count``, and the one-based ``recovery_ranks`` of
candidates whose RMSD is strictly below ``rmsd_threshold_A``. Sites and
references must share a receptor coordinate frame. All coordinates are XYZ
triples in angstroms.

For each site and reference, the RMS distance to the cube gives a lower bound
on the RMSD of any pose whose heavy atoms fit that cube. The bound permits
independent atom displacement and applies under any symmetry permutation.
The report compares the best nominal and tolerance-adjusted bounds over all
site/reference pairs with recovery in the supplied candidate pool. Reference
indices in the report are one-based. A bound below the threshold leaves room
for recovery under the containment constraint alone.
"""

import argparse
import json
import math
from pathlib import Path


def box_rmsd_lower_bound(reference, center, half_width):
    """Get the RMS distance from the reference heavy atoms to a closed cube."""
    squared_distance = math.fsum(
        max(abs(coordinate - origin) - half_width, 0.0) ** 2
        for point in reference
        for coordinate, origin in zip(point, center, strict=True)
    )
    return math.sqrt(squared_distance / len(reference))


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return value


def _integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}")
    return value


def _array(value, label, *, empty=False):
    if not isinstance(value, list) or (not value and not empty):
        raise ValueError(f"{label} must be {'an' if empty else 'a nonempty'} array")
    return value


def _point(value, label):
    if len(_array(value, label)) != 3:
        raise ValueError(f"{label} must have three coordinates")
    return tuple(_number(coordinate, label) for coordinate in value)


def _best_box(sites, references, half_width):
    bound, rank, index = min(
        (box_rmsd_lower_bound(reference, center, half_width), rank, index)
        for rank, center in sites
        for index, reference in enumerate(references, start=1)
    )
    return {"rmsd_lower_bound_A": bound, "site_rank": rank, "reference_index": index}


def _case_coverage(case, half_width, tolerance, threshold, top_k):
    key = case["key"]
    if not isinstance(key, str) or not key:
        raise ValueError("case keys must be nonempty strings")
    sites = [
        (_integer(site["rank"], "site rank"), _point(site["center_A"], "site center"))
        for site in _array(case["sites"], "sites")
    ]
    if len({rank for rank, _ in sites}) != len(sites):
        raise ValueError("site ranks must be unique")
    references = [
        [_point(point, "reference heavy atom") for point in _array(reference, "reference")]
        for reference in _array(case["references_A"], "references_A")
    ]
    if any(len(reference) != len(references[0]) for reference in references):
        raise ValueError("all references must have the same heavy-atom count")
    count = _integer(case["candidate_count"], "candidate_count", minimum=0)
    ranks = [_integer(rank, "recovery rank")
             for rank in _array(case["recovery_ranks"], "recovery_ranks", empty=True)]
    if len(set(ranks)) != len(ranks) or any(rank > count for rank in ranks):
        raise ValueError("recovery ranks must be unique and within candidate_count")
    first_rank = min(ranks, default=None)
    nominal = _best_box(sites, references, half_width)
    effective = _best_box(sites, references, half_width + tolerance)
    excluded = effective["rmsd_lower_bound_A"] >= threshold

    if excluded:
        outcome = "inconsistent_recovery" if ranks else "geometrically_excluded"
    elif not ranks:
        outcome = "miss_within_geometric_bound"
    elif first_rank > top_k:
        outcome = "recovered_below_top_k"
    else:
        outcome = "recovered_in_top_k"

    return {
        "key": key, "nominal": nominal, "effective": effective,
        "candidate_count": count, "first_recovery_rank": first_rank, "outcome": outcome,
    }


def summarize(panel):
    """Return per-case box bounds and cohort totals for the supplied outcome ranks."""
    size = _number(panel["box_size_A"], "box_size_A")
    tolerance = _number(panel.get("box_tolerance_A", 0.0), "box_tolerance_A")
    threshold = _number(panel.get("rmsd_threshold_A", 2.0), "rmsd_threshold_A")
    top_k = _integer(panel.get("top_k", 9), "top_k")
    if size <= 0 or tolerance < 0 or threshold <= 0:
        raise ValueError("box size and RMSD threshold must be positive and tolerance nonnegative")

    cases = []
    for case in _array(panel["cases"], "cases"):
        try:
            cases.append(_case_coverage(case, size / 2, tolerance, threshold, top_k))
        except (KeyError, ValueError, TypeError) as error:
            label = case.get("key", "unknown case") if isinstance(case, dict) else "unknown case"
            raise ValueError(f"{label}: {error}") from error
    if len({case["key"] for case in cases}) != len(cases):
        raise ValueError("case keys must be unique")

    totals = {
        "cases": len(cases),
        "nominally_contained": sum(case["nominal"]["rmsd_lower_bound_A"] == 0 for case in cases),
        "contained_with_tolerance": sum(case["effective"]["rmsd_lower_bound_A"] == 0 for case in cases),
        "below_threshold_bound": sum(case["effective"]["rmsd_lower_bound_A"] < threshold for case in cases),
        "candidate_recovery": sum(case["first_recovery_rank"] is not None for case in cases),
        "top_k_recovery": sum(case["first_recovery_rank"] is not None
                              and case["first_recovery_rank"] <= top_k for case in cases),
    }
    outcomes = {outcome: [case["key"] for case in cases if case["outcome"] == outcome]
                for outcome in ("geometrically_excluded", "miss_within_geometric_bound",
                                "recovered_below_top_k", "recovered_in_top_k", "inconsistent_recovery")}
    return {
        "box_size_A": size, "box_tolerance_A": tolerance, "rmsd_threshold_A": threshold,
        "top_k": top_k, "totals": totals, "outcomes": outcomes, "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("panel", type=Path, help="JSON containing sites, references, and pose recovery ranks")
    args = parser.parse_args()
    try:
        report = summarize(json.loads(args.panel.read_text(encoding="utf-8")))
    except (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
