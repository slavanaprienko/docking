"""Paired estimates in percentage points, keeping related cases together."""

from collections import defaultdict
import csv
from pathlib import Path
import numpy as np


def grouped(case_groups, values):
    """One row per case. A column can average repeated trials of that case."""
    if (
        values.ndim != 2
        or len(case_groups) != len(values)
        or not len(values)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid comparison matrix")
    mapping = defaultdict(lambda: defaultdict(list))
    for i, (family, group) in enumerate(case_groups):
        mapping[family][group].append(i)
    for family, source in sorted(mapping.items()):
        rows = [v for _, v in sorted(source.items())]
        counts = np.array([len(ix) for ix in rows])
        totals = np.add.reduceat(
            values[np.concatenate(rows)], counts.cumsum() - counts, axis=0
        )
        yield family, counts, totals


def resample(case_groups, values, *, draws=10000, seed=17):
    """Sample groups with replacement within each benchmark, preserving its weight."""
    rng = np.random.default_rng(seed)
    samples = np.zeros((draws, values.shape[1]))
    groups = []
    for _, counts, totals in grouped(case_groups, values.astype(float)):
        n = len(counts)
        groups.append(totals / counts[:, None])
        weight = 100 * int(counts.sum()) / len(values)
        if n == 1:
            samples += weight * totals[0] / counts[0]
            continue
        for i in range(0, draws, 256):
            size = min(256, draws - i)
            mass = rng.multinomial(n, np.full(n, 1.0 / n), size=size).astype(float)
            samples[i : i + size] += weight * (mass @ totals) / (mass @ counts)[:, None]
    return np.concatenate(groups), samples


def estimate(case_groups, values, *, draws=10000, seed=17):
    means, samples = resample(case_groups, values, draws=draws, seed=seed)
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    return len(means), 100 * values.mean(0), 100 * means.mean(0), lo, hi


def simultaneous(case_groups, values, *, draws=10000, seed=17):
    """One common error band from the largest paired deviation in each draw."""
    _, samples = resample(case_groups, values, draws=draws, seed=seed)
    center = 100 * values.mean(0)
    radius = np.quantile(np.abs(samples - center).max(1), 0.95)
    return center, center - radius, center + radius


def paired(groups, labels, comparisons, *, draws=10000):
    if (
        not comparisons
        or not labels
        or len(groups) != len(labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Need distinct observations and paired methods")
    data = np.stack(
        [np.stack([x, y], axis=0) for x, y in comparisons.values()], axis=-1
    )
    if data.ndim == 3:
        data = data[:, :, None, :]
    if (
        data.ndim != 4
        or data.shape[1] != len(groups)
        or not np.isin(data, [0, 1]).all()
    ):
        raise ValueError("Expected a binary outcome per case, method and seed")
    control, trial = data.astype(np.int8)
    delta = trial - control
    ng, mean, balanced, low, high = estimate(groups, delta.mean(1), draws=draws)
    results = []
    for j, (control_name, arm_name) in enumerate(comparisons):
        results.append(
            dict(
                control=control_name,
                method=arm_name,
                cases=len(labels),
                groups=ng,
                seeds=delta.shape[1],
                before=int(control[:, :, j].sum()),
                after=int(trial[:, :, j].sum()),
                gained=int((delta[:, :, j] > 0).sum()),
                lost=int((delta[:, :, j] < 0).sum()),
                delta_pp=round(float(mean[j]), 5),
                equal_groups_pp=round(float(balanced[j]), 5),
                lower_pp=round(float(low[j]), 5),
                upper_pp=round(float(high[j]), 5),
            )
        )
    return results


def save(path, records):
    path = Path(path)
    with path.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=tuple(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
