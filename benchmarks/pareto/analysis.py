"""Paired accuracy differences, empirical speed frontiers and descriptive uncertainty."""
from collections import defaultdict
from math import ceil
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
        stats.update(mean=fmean(times), median=median(times), p95=sorted(times)[ceil(.95*len(times))-1])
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


def flexibility(study):
    """Separate marked cases using the query's rotatable bond count before search.

    A conformer-generation timeout must remain in the eligible set. Case assignment
    never looks at whether a pose was written or at any evaluation result.
    """
    groups = {"flexible": [], "less-flexible": []}
    for key, case in study.cases.items():
        if not case.occupied:
            continue
        counts = {int(count) for source in (study.warm_calls, study.cold_calls)
                  for name in ("w1", "w4")
                  if (count := source[name][key]["rotors"]) not in ("", None)}
        require(len(counts) == 1 and min(counts) >= 0,
                f"Missing or inconsistent query flexibility for {key}")
        groups["flexible" if counts.pop() >= 4 else "less-flexible"].append(key)
    return groups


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


def frontier_frequency(cases, results, common, *, repeats=10000, seed=17):
    """Resample receptor groups and recompute *both* coordinates of each point.

    Each family's original number of cases gives its weight for hits. Its number
    of common timed cases gives its weight for the clock. A failed conversion
    remains a miss even when it has no clock.
    """
    require(repeats > 0 and cases and results, "Empty frontier study")
    timed = set(common)
    require(timed <= cases.keys() and len(timed) == len(common), "Invalid clock subset")
    methods = list(results)
    groups = defaultdict(lambda: defaultdict(list))
    for key, case in sorted(cases.items()):
        groups[case.family][case.group].append(key)
    strata = []
    for _, grouped in sorted(groups.items()):
        full = list(grouped.values())
        clocks = [[k for k in g if k in timed] for g in full]
        ns, nt = list(map(len, full)), list(map(len, clocks))
        require(len(ns) >= 2 and sum(nt), "Insufficient independent groups or timing coverage")
        columns = []
        for key in methods:
            scores = results[key]
            hits = [sum(scores[k].hit for k in g) for g in full]
            times = [sum(scores[k].seconds for k in g) for g in clocks]
            columns.append((hits, times))
        strata.append((ns, nt, sum(ns), sum(nt), columns))
    rng = Random(seed)
    kept = dict.fromkeys(methods, 0)
    for _ in range(repeats):
        hits = [0.] * len(methods)
        times = [0.] * len(methods)
        for ns, nt, count, timed_count, columns in strata:
            draw = rng.choices(range(len(ns)), k=len(ns))
            n = sum(map(nt.__getitem__, draw))
            require(n > 0, "Resample has no timed observations in a family")
            hit_scale = count / sum(map(ns.__getitem__, draw))
            time_scale = timed_count / n
            for i, (h, t) in enumerate(columns):
                hits[i] += hit_scale * sum(map(h.__getitem__, draw))
                times[i] += time_scale * sum(map(t.__getitem__, draw))
        for name in frontier(dict(zip(methods, zip(times, hits)))):
            kept[name] += 1
    return {key: n / repeats for key, n in kept.items()}


def macro(cases, outcomes):
    grouped = defaultdict(list)
    for k, case in cases.items():
        grouped[case.family, case.group].append(outcomes[k].hit)
    return fmean(fmean(values) for values in grouped.values())
