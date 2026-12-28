"""Paired external comparisons. Resample registered protein groups, never individual poses."""

from collections import defaultdict
import random

import numpy as np

METHODS = ("jade", "ensemble", "gnina", "smina", "vina", "qvina2")
LABELS = (
    "Jade",
    "GNINA default",
    "GNINA fast",
    "smina",
    "AutoDock Vina",
    "QuickVina 2",
)


def rounded(numbers):
    return [round(float(v), 6) for v in numbers]


def rows(outcomes, groups):
    bins = defaultdict(list)
    for k, g in groups.items():
        if not g:
            raise ValueError("A registered group is required for paired intervals")
        bins[g].append(k)
    if any(set(by_case) != set(groups) for by_case in outcomes.values()) or set(
        outcomes
    ) != set(METHODS):
        raise ValueError("Unmatched case roster")
    counts = []
    for _, keys in sorted(bins.items()):
        results = []
        for method in METHODS:
            q = [outcomes[method][k] for k in keys]
            valid = sum(r.valid for r in q)
            strict = sum(r.valid and r.rmsd <= 1 for r in q)
            near = sum(r.near for r in q)
            failed = sum(r.failure is not None for r in q)
            shared = sum(
                r.valid and outcomes["jade"][k].valid
                for r, k in zip(q, keys, strict=True)
            )
            results.append([valid, strict, near, failed, shared])
        counts.append([len(keys), results])
    return counts


def inspect(counts, draws=10000):
    """Match the original panel bootstrap, including its sorted group order and RNG."""
    sizes = np.array([n for n, _ in counts])
    values = np.array([m for _, m in counts])
    g = len(sizes)
    if (
        g < 2
        or sizes.shape != (g,)
        or sizes.dtype.kind != "i"
        or values.dtype.kind != "i"
        or min(sizes) < 1
        or values.shape != (g, len(METHODS), 5)
        or values.min() < 0
        or draws < 2
    ):
        raise ValueError("Invalid counts")
    hits, strict, near, failed, shared = values.transpose(2, 0, 1)
    if (
        np.any(strict > hits)
        or np.any(hits > near)
        or np.any(near + failed > sizes[:, None])
        or np.any(shared > hits)
        or np.any(shared > hits[:, 0:1])
        or np.any(hits + hits[:, 0:1] - shared > sizes[:, None])
        or np.any(shared[:, 0] != hits[:, 0])
    ):
        raise ValueError("Impossible paired outcomes")
    rng = random.Random(17)
    indices = range(g)
    # One multiplicity vector per draw lets every product use identical resamples.
    freq = np.array(
        [np.bincount(rng.choices(indices, k=g), minlength=g) for _ in range(draws)],
        dtype=np.float64,
    )
    fractions = hits / sizes[:, None]
    macro = freq @ fractions / g
    pooled = (freq @ hits) / (freq @ sizes)[:, None]

    def interval(series):
        s = np.sort(series, axis=0)
        return [
            rounded((lo, hi))
            for lo, hi in zip(
                s[int(0.025 * (draws - 1))], s[int(0.975 * (draws - 1))], strict=True
            )
        ]

    n = int(sizes.sum())
    result = dict(cases=n, groups=g, counts=counts)
    result.update(
        {
            k: v.sum(axis=0).tolist()
            for k, v in (
                ("hits", hits),
                ("within_1", strict),
                ("geometry", near),
                ("failures", failed),
                ("gained", hits[:, 0:1] - shared),
                ("lost", hits - shared),
            )
        }
    )
    total = hits.sum(axis=0) / n
    means = fractions.mean(axis=0)
    return dict(
        **result,
        rate=rounded(total),
        macro=rounded(means),
        interval=interval(pooled),
        macro_interval=interval(macro),
        delta=rounded(total[0] - total),
        delta_interval=interval(pooled[:, 0:1] - pooled),
        delta_macro=rounded(means[0] - means),
        delta_macro_interval=interval(macro[:, 0:1] - macro),
    )
