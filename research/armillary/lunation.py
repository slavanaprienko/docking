"""Audit the first five corrected orientations after freezing the decisions.

All output is aggregate. Outcome data stay on this side of the fitting boundary.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from research.keystone import sheet
from research.tributary.kit import Training, load, digest, sha, write
from . import equator, zenith, zodiac
from .samples import require


def summarize(g, d, y, pick):
    """Count recoverable misses, boundary errors and genuine failures to propose."""
    require(
        d.shape == y.shape
        and y.dtype.kind == "b"
        and not np.any(y & (d > 2))
        and len(g) == len(pick) == len(d)
        and np.all((pick >= 0) & (pick < 5)),
        "Inconsistent recovery table",
    )
    rows = np.arange(len(g))
    chosen = y[rows, pick]
    distance = d[rows, pick]
    best = y[:, :5].any(1)
    additional = y.any(1)
    close = d.min(1)
    count = y[:, :5].sum(1)
    miss = ~chosen
    require(np.isfinite(distance).all(), "Incomplete prediction")
    masks = {
        "within_1": chosen & (distance <= 1),
        "hit": chosen,
        "within_2_but_invalid": miss & (distance <= 2),
        "near_2_to_2_5": (distance > 2) & (distance <= 2.5),
        "multiple_valid_first_five": count >= 2,
        "one_valid_first_five": count == 1,
        "valid_first_five": best,
        "valid_only_later": additional & ~best,
        "none_valid": ~additional,
        "none_within_2": close > 2,
        "no_hit_close_to_2": (close > 2) & (close <= 2.5),
        "rescued_by_other_five": miss & best,
        "alternative_distance_le_2_5": miss & best & (distance <= 2.5),
        "alternative_distance_2_5_to_4": miss
        & best
        & (distance > 2.5)
        & (distance <= 4),
        "alternative_distance_over_4": miss & best & (distance > 4),
        "other_five_valid_within_1": miss & (y[:, :5] & (d[:, :5] <= 1)).any(1),
        "failed_first_pass_after_5": ~best & (close > 2.5),
    }
    total = np.bincount(g)
    require((total > 0).all(), "Non-consecutive group index")
    result = {}
    for name, mask in masks.items():
        num = np.bincount(g, weights=mask)
        result[name] = dict(
            count=int(mask.sum()),
            groups=int((num > 0).sum()),
            rate=float((num / total).mean()),
        )
    return result


def run(kit, base, out):
    with Training(kit) as t:
        s, _, _, _, stamp = zenith.read(t, base)
        cohort = sheet.masks(t)
        d, y, source = zodiac.read(base, s, check=True)
        good, _ = equator.hits(s, d, y)
        grid = s.grid[s.check, :9]
        distance = np.where(grid >= 0, d[grid], np.inf)
        old, _, _ = equator.old_choices(s, base)
        book = load(base / "kepler.json")
        label = "learned.start.5.first.hold1.25"
        require(
            book["predictions"] == digest(book["choices"])
            and book["models"][label]["source_hash"] == stamp
            and book["study"] == digest(s.header),
            "Unexpected predictions",
        )
        picks = {
            "truss_moved": old["control"],
            "balance": old["response.rings.5.first.hold1.25"],
            "kepler": np.array(book["choices"][label]),
        }
        report = {}
        for task, (idx, g, _) in cohort.items():
            summary = {
                k: summarize(g, distance[idx], good[idx], v[idx])
                for k, v in picks.items()
            }
            report[task] = summary
        require(
            report["cross"]["kepler"]["hit"]["count"]
            == load(base / "analysis/kepler.json")["results"][label]["cross"]["hits"],
            "Inconsistent control",
        )
        write(
            out,
            dict(source=sha(__file__), motions=stamp, labels=source, results=report),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
