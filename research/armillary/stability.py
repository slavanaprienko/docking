"""Assess sensitivity to protein-group sampling after the development decision.

This is a diagnostic of frozen predictions. No result from here selects or fits
a model. It cannot account for the adaptive design of the experiments.
"""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from .audit import HERE, rank, read, require
from research.tributary.kit import digest, load


def draws(groups, n=10000):
    picks = np.random.default_rng(17).integers(groups, size=(n, groups))
    return np.stack([np.bincount(p, minlength=groups) for p in picks]) / groups


def maximum_error(delta, weights):
    """Largest absolute departure from a model's own mean, per resample.

    Apply exactly the same resampled groups to every method. Duplicating a
    result, e.g. a repeated control, therefore has no effect on the maximum.
    """
    require(
        delta.ndim == weights.ndim == 2
        and delta.shape[1] == weights.shape[1] > 1
        and len(delta) > 0
        and len(weights) > 0
        and np.isfinite(delta).all()
        and np.all(weights >= 0)
        and np.allclose(weights.sum(axis=1), 1),
        "Invalid group sample",
    )
    centered = delta - delta.mean(axis=1, keepdims=True)
    e = np.zeros(len(weights))
    for i in range(0, len(centered), 128):
        batch = weights @ centered[i : i + 128].T
        e = np.maximum(e, np.max(np.abs(batch), axis=1))
    return e


def points(value):
    return np.round(100 * np.asarray(value), 6).tolist()


def interval(delta, weights):
    estimates = weights @ delta
    return dict(
        delta_pp=points(delta.mean()),
        paired_95_pp=points(np.quantile(estimates, [0.025, 0.975])),
        group_omission_range_pp=points(
            [(delta.sum() - f(delta)) / (len(delta) - 1) for f in (np.max, np.min)]
        ),
    )


def compare(data, choices):
    rows = [r for r in data["rows"] if r["kind"] == "prediction"]
    keys = {(r["study"], r["method"]): i for i, r in enumerate(rows)}
    require(choices and len(keys) == len(rows), "Missing or repeated decision")
    indices = [keys[r["study"], r["method"]] for r in choices]
    ref = keys["bounds", "truss"]
    summary = {}
    for task in ("cross", "redock"):
        size, folds = np.array(data["groups"][task]).T
        require(np.all(size > 0) and np.any(size > 1), "Invalid group sizes")
        hits = np.array([r["paired"][task] for r in rows])[:, :, 0]
        delta = (hits - hits[ref]) / size
        weights = draws(len(size))
        spread = np.quantile(maximum_error(delta, weights), 0.95)
        leader = delta[indices[0]]
        summary[task] = dict(
            groups=len(size),
            profiles=len(np.unique(hits, axis=0)),
            winner_vs_truss=interval(leader, weights),
            no_singletons_pp=points(leader[size > 1].mean()),
            omit_one_fold_pp=points([leader[folds != k].mean() for k in range(1, 6)]),
            max_absolute_error_95_pp=points(spread),
            winner_band_pp=points(leader.mean() + spread * np.array([-1, 1])),
            winner_vs_others=[
                dict(
                    study=rows[i]["study"],
                    method=rows[i]["method"],
                    **interval(leader - delta[i], weights),
                )
                for i in indices[1:]
            ],
        )
    return dict(
        rows=len(rows),
        selected=[rows[indices[0]]["study"], rows[indices[0]]["method"]],
        seed=17,
        draws=10000,
        **summary,
    )


def run(folder):
    choice = load(folder / "selection.json")
    data, rows = read(folder, "groups", "study.csv")
    selected = rank(data, rows)
    require(
        choice["ledger"] == digest(data)
        and selected == choice["qualified"]
        and selected
        and selected[0] == choice["selected"],
        "Different data, eligibility or ranking",
    )
    return compare(data, selected)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE / "evidence")
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True, indent=2))
