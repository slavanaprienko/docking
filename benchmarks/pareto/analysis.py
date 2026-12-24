"""Paired accuracy differences, empirical speed frontiers and descriptive uncertainty."""
from collections import defaultdict
from random import Random
from statistics import fmean, median

from .study import FAMILIES, LIBRARY, require


def percentile(values, fraction):
    ordered = sorted(values)
    x = fraction * (len(ordered)-1)
    lo = int(x)
    return ordered[lo] + (x-lo) * (ordered[min(lo+1, len(ordered)-1)] - ordered[lo])


def frontier(points):
    """Keep a point unless another is at least as accurate and fast, with one strict improvement."""
    return {name for name, (time, hits) in points.items()
            if not any(t <= time and h >= hits and (t < time or h > hits) for t, h in points.values())}


def points(panel, methods):
    return {name: (fmean(r.seconds for r in panel[name].values()), sum(r.hit for r in panel[name].values()))
            for name in methods}


def batch_points(study):
    return {name: (sum(study.durations[name].values()) / len(study.members),
                   sum(r.hit for r in study.batch[name].values())) for name in LIBRARY}


def ready(rows, subset):
    return [rows[k] for k in subset]


def describe(rows):
    values = list(rows)
    times = [r.seconds for r in values if r.seconds is not None]
    stats = dict(n=len(values), hits=sum(r.hit for r in values), geometric=sum(r.near for r in values),
                 errors=sum(bool(r.error) for r in values), timed=len(times))
    if times:
        stats.update(mean=fmean(times), median=median(times), p95=percentile(times, .95))
    return stats


def difference(before, after, keys):
    a = sum(before[k].hit for k in keys)
    b = sum(after[k].hit for k in keys)
    gained = sum(after[k].hit and not before[k].hit for k in keys)
    return a, b, gained, gained+a-b


def partitions(cases):
    """Keep old and added groups with matching IDs together within their benchmark."""
    yield "All cases", list(cases)
    for label, test in [
        ("Original", lambda k: not k[0].endswith("-added")),
        ("Added", lambda k: k[0].endswith("-added")),
        ("Cross-docking", lambda k: cases[k].family != "posebusters"),
        ("Occupied cross-docks", lambda k: cases[k].occupied),
        ("Astex apo", lambda k: cases[k].site == "apo"),
        ("PoseX-CD human, original", lambda k: k[0] == "posex"),
        ("PoseX-CD human, added", lambda k: cases[k].cohort == "posex-extension-human"),
        ("PoseX-CD nonhuman, added", lambda k: cases[k].cohort == "posex-extension-nonhuman"),
    ]:
        yield label, [k for k in cases if test(k)]
    for family, label in FAMILIES.items():
        yield label, [k for k, c in cases.items() if c.family == family]


def intervals(cases, contrasts, *, repeats=10000, seed=17):
    """Cluster bootstrap, stratified by family. Every method uses the same draws.

    Each family keeps its original weight, including when cluster sizes differ
    between resamples. Within each family cases carry equal weight.
    """
    grouped = defaultdict(lambda: defaultdict(list))
    for key, case in sorted(cases.items()):
        grouped[case.family][case.group].append(key)
    require(all(len(v) > 1 for v in grouped.values()), "Need two or more groups per family")
    rng = Random(seed)
    samples = [[0.] * repeats for _ in contrasts]
    for family, cases_by_group in sorted(grouped.items()):
        groups = list(cases_by_group.values())
        sizes = list(map(len, groups))
        deltas = [[sum(int(b[k].hit) - int(a[k].hit) for k in keys) for keys in groups]
                  for a, b in contrasts]
        weight = 100. * sum(sizes) / len(cases)
        # Sampling indices keeps a receptor group intact every time it is drawn.
        population = range(len(groups))
        for i in range(repeats):
            draw = rng.choices(population, k=len(groups))
            scale = weight / sum(map(sizes.__getitem__, draw))
            for values, dst in zip(deltas, samples):
                dst[i] += scale * sum(map(values.__getitem__, draw))
    return [(percentile(sample, .025), percentile(sample, .975)) for sample in samples]


def macro(cases, outcomes):
    grouped = defaultdict(list)
    for k, case in cases.items():
        grouped[case.family, case.group].append(outcomes[k].hit)
    return fmean(fmean(values) for values in grouped.values())
