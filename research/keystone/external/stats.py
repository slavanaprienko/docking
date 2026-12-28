"""Recount the historical panels from paired counts in registered group order."""

from collections import defaultdict
import random

import numpy as np

from research.rapids.external.stats import (
    LABELS as BASE_LABELS,
    METHODS as BASE_METHODS,
)

METHODS = ("truss", *BASE_METHODS)
LABELS = ("Truss", *BASE_LABELS)
FIELDS = [
    "valid_2A",
    "valid_1A",
    "geometric_2A",
    "failed_command_or_score",
    "also_recovered_by_truss",
]
BOOTSTRAP = dict(draws=10000, seed=17, unit="registered_group")


def tabulate(outcomes, groups):
    if set(outcomes) != set(METHODS) or any(
        set(r) != set(groups) for r in outcomes.values()
    ):
        raise ValueError("Different panels or missing methods")
    by_group = defaultdict(list)
    for k, g in groups.items():
        if not g:
            raise ValueError("Missing group")
        by_group[g].append(k)
    result = []
    for _, keys in sorted(by_group.items()):
        counts = []
        for method in METHODS:
            values = [outcomes[method][k] for k in keys]
            counts.append(
                [
                    sum(x.valid for x in values),
                    sum(x.valid and x.rmsd <= 1 for x in values),
                    sum(x.near for x in values),
                    sum(x.failure is not None for x in values),
                    sum(
                        x.valid and outcomes["truss"][k].valid
                        for x, k in zip(values, keys, strict=True)
                    ),
                ]
            )
        result.append([len(keys), counts])
    return result


def rounded(values):
    return [round(float(x), 6) for x in values]


def inspect(counts, *, draws=10000):
    """Use the historical benchmark's order statistics and resample each group intact."""
    n = np.array([v for v, _ in counts])
    data = np.array([m for _, m in counts])
    g = len(n)
    if (
        draws < 2
        or g < 2
        or n.dtype.kind != "i"
        or n.shape != (g,)
        or n.min() < 1
        or data.shape != (g, len(METHODS), len(FIELDS))
        or data.dtype.kind != "i"
        or data.min() < 0
    ):
        raise ValueError("Malformed external group table")
    hits, strict, geometry, failures, shared = data.transpose(2, 0, 1)
    if (
        np.any(strict > hits)
        or np.any(hits > geometry)
        or np.any(geometry + failures > n[:, None])
        or np.any(shared > hits)
        or np.any(shared > hits[:, :1])
        or np.any(hits + hits[:, :1] - shared > n[:, None])
        or np.any(shared[:, 0] != hits[:, 0])
    ):
        raise ValueError("Impossible group outcomes")
    result = dict(cases=int(n.sum()), groups=g, counts=counts)
    for label, values in (
        ("hits", hits),
        ("within_1", strict),
        ("geometry", geometry),
        ("failures", failures),
        ("gained", hits[:, :1] - shared),
        ("lost", hits - shared),
    ):
        result[label] = values.sum(axis=0).tolist()
    rng = random.Random(BOOTSTRAP["seed"])
    indices = range(g)
    weights = np.asarray(
        [np.bincount(rng.choices(indices, k=g), minlength=g) for _ in range(draws)],
        dtype=float,
    )
    positions = [int(p * (draws - 1)) for p in (0.025, 0.975)]

    def limits(sample):
        return [rounded(pair) for pair in np.sort(sample, axis=0)[positions].T]

    for key, ci, delta, estimate, sample in (
        (
            "rate",
            "interval",
            "delta",
            hits.sum(axis=0) / n.sum(),
            (weights @ hits) / (weights @ n)[:, None],
        ),
        (
            "macro",
            "macro_interval",
            "delta_macro",
            (hits / n[:, None]).mean(axis=0),
            weights @ (hits / n[:, None]) / g,
        ),
    ):
        result[key] = rounded(estimate)
        result[ci] = limits(sample)
        result[delta] = rounded(estimate[0] - estimate)
        result[delta + "_interval"] = limits(sample[:, :1] - sample)
    return result


def compare_control(result, old):
    """Every method shared with the published Jade table must retain its original counts."""
    if any(result[k] != old[k] for k in ("cases", "groups")):
        raise ValueError("Different cohort sizes")
    for (size, row), (prior_size, prior) in zip(
        result["counts"], old["counts"], strict=True
    ):
        if size != prior_size or [q[:4] for q in row[1:]] != [q[:4] for q in prior]:
            raise ValueError("Control group outcomes changed")
    for key in (
        "rate",
        "interval",
        "macro",
        "macro_interval",
        "hits",
        "within_1",
        "geometry",
        "failures",
    ):
        if result[key][1:] != old[key]:
            raise ValueError(f"Historical {key} changed")
