"""A single CPU table for the README, terminal and offline chart."""

import csv
from dataclasses import dataclass
from io import StringIO
from math import ceil
from statistics import fmean, median

from benchmarks.pareto.analysis import frontier
from benchmarks.pareto.run import recipe
from benchmarks.pareto.study import finite, require
from .config import BOX, CONTROLS, PANELS_BY_NAME, PRESETS, REFERENCE, ROOT, is_trim, mode, name

CSV = ROOT / "comparison.csv"
FIELDS = (
    "panel",
    "subset",
    "setting",
    "engine",
    "profile",
    "search_budget",
    "input_policy",
    "reference_cases",
    "cases",
    "valid_top1",
    "valid_percent",
    "within_2A",
    "errors",
    "common_timed",
    "mean_s",
    "median_s",
    "p95_s",
    "trim_frontier",
)


@dataclass(frozen=True)
class Result:
    key: str
    n: int
    hits: int
    near: int
    errors: int
    guided: int
    timed: int
    mean: float
    median: float
    p95: float

    @property
    def percent(self):
        return 100 * self.hits / self.n

    @property
    def recovery(self):
        return f"{self.hits:,} ({self.percent:.1f}%)"

    def row(self, panel, best):
        k = self.key
        profile, budget, _ = recipe(k) if is_trim(k) else ("", "", True)
        return (
            panel,
            PANELS_BY_NAME[panel],
            k,
            name(k),
            profile,
            budget,
            mode(k),
            self.guided,
            self.n,
            self.hits,
            f"{self.percent:.4f}",
            self.near,
            self.errors,
            self.timed,
            self.mean,
            self.median,
            self.p95,
            int(k in best) if is_trim(k) else "",
        )


def speed_order(r):
    return r.mean, -r.hits, r.key


def accuracy_order(r):
    return -r.hits, r.mean, r.key


def frontier_keys(data):
    """Measure each input policy against other Trim commands using the same policy."""
    keep = set()
    for policy in (BOX, REFERENCE):
        keep.update(
            frontier({k: (r.mean, r.hits) for k, r in data.items() if is_trim(k) and mode(k) == policy})
        )
    return keep


def summarize(study, keys):
    # An engine failure after launch counts in the clock. A preparation
    # failure without a timer removes this case from *every* method's clock.
    timed = [k for k in keys if all(m[k].seconds is not None for m in study.values.values())]
    if not timed:
        raise ValueError("No measured cases shared by all methods")
    references = sum(study.cases[k].occupied for k in keys)
    rows = {}
    for setting, values in study.values.items():
        times = sorted(values[k].seconds for k in timed)
        rows[setting] = Result(
            setting,
            len(keys),
            sum(values[k].hit for k in keys),
            sum(values[k].near for k in keys),
            sum(bool(values[k].error) for k in keys),
            references if mode(setting) == REFERENCE else 0,
            len(times),
            fmean(times),
            median(times),
            times[ceil(0.95 * len(times)) - 1],
        )
    return rows


def comparison(study):
    out = StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for panel, keys in study.subsets.items():
        data = summarize(study, keys)
        best = frontier_keys(data)
        for r in sorted(data.values(), key=accuracy_order):
            writer.writerow(r.row(panel, best))
    return out.getvalue()


def tables(text):
    """Parse and cross-check all bundled profile measurements before making a recommendation."""
    out, lines = {}, {}
    rows = csv.DictReader(StringIO(text))
    require(tuple(rows.fieldnames or ()) == FIELDS, "Unrecognized CPU table format")
    for item in rows:
        panel, k = item["panel"], item["setting"]
        data = out.setdefault(panel, {})
        require(panel in PANELS_BY_NAME and k not in data, "Unknown panel or repeated measurement")
        r = Result(
            k,
            *(
                int(item[x])
                for x in ("cases", "valid_top1", "within_2A", "errors", "reference_cases", "common_timed")
            ),
            *(finite(item[x], positive=True) for x in ("mean_s", "median_s", "p95_s")),
        )
        require(
            0 < r.timed <= r.n
            and 0 <= r.hits <= r.near <= r.n
            and 0 <= r.errors <= r.n - r.hits
            and 0 <= r.guided <= r.n
            and (mode(k) == REFERENCE or r.guided == 0)
            and r.p95 >= r.median,
            "Inconsistent CPU counts or timing",
        )
        data[k] = r
        lines[panel, k] = tuple(item.values())
    require(out.keys() == PANELS_BY_NAME.keys(), "Missing CPU results")
    require(set(PRESETS + CONTROLS) <= out["main"].keys(), "Missing profile defaults or comparators")
    for panel, data in out.items():
        best = frontier_keys(data)
        require(
            data.keys() == out["main"].keys() and len({(r.n, r.timed) for r in data.values()}) == 1,
            "Different configurations or denominators",
        )
        require(
            len({r.guided for k, r in data.items() if mode(k) == REFERENCE}) == 1,
            "Different reference coverage",
        )
        for k, r in data.items():
            require(
                lines[panel, k] == tuple(map(str, r.row(panel, best))), "Profile, frontier or value mismatch"
            )
    return out
