"""Render current CPU results from verified paired calls. One denominator per comparison."""

from benchmarks.pareto.analysis import intervals
from benchmarks.pareto.report import table
from benchmarks.pareto.study import FAMILIES
from .config import (
    BY_FAMILY,
    CONTROLS,
    DEFAULTS,
    PRESETS,
    REFERENCE,
    BOX,
    SUFFIX,
    name,
    fraction,
    mode,
    is_trim,
)
from .results import accuracy_order, frontier_keys, speed_order


def first_rows(data):
    return sorted((data[key] for key in (*PRESETS, *CONTROLS)), key=accuracy_order)


def mark(cell, condition):
    return f"**{cell}**" if condition else cell


def label(key):
    return "Reference" if mode(key) == REFERENCE else "Box only"


def cpu_table(groups):
    rows = first_rows(groups["main"])
    best = max(r.hits for r in rows)
    fastest = min(r.mean for r in rows)
    return table(
        ["CPU engine", "Pocket input", f"Valid top-1 ({rows[0].n:,})", "Mean s", "Median s", "P95 s"],
        [
            [
                name(r.key),
                label(r.key),
                mark(r.recovery, r.hits == best),
                mark(f"{r.mean:.2f}", r.mean == fastest),
                f"{r.median:.2f}",
                f"{r.p95:.2f}",
            ]
            for r in rows
        ],
    )


def dataset_table(groups):
    keys = [r.key for r in first_rows(groups["main"])]
    headers = ["CPU engine", "Pocket input"]
    values = {k: [] for k in keys}
    for panel, family in zip(BY_FAMILY, FAMILIES.values(), strict=True):
        data = groups[panel]
        headers.append(f"{family} ({data[keys[0]].n:,})")
        best = max(data[k].hits for k in keys)
        for k in keys:
            values[k].append(mark(f"{data[k].hits:,}", data[k].hits == best))
    return table(headers, [[name(k), label(k), *values[k]] for k in keys])


def budgets(data, policy):
    rows = sorted((r for k, r in data.items() if is_trim(k) and mode(k) == policy), key=speed_order)
    leading = frontier_keys(data)
    return table(
        [
            "Trim profile",
            "Budget",
            "Valid top-1",
            "Within 2 Å",
            "Errors",
            "Mean s",
            "Median s",
            "P95 s",
            "Frontier",
        ],
        [
            [
                name(r.key).removeprefix("Trim "),
                fraction(r.key),
                r.recovery,
                r.near,
                r.errors,
                f"{r.mean:.3f}",
                f"{r.median:.3f}",
                f"{r.p95:.3f}",
                "Yes" if r.key in leading else "No",
            ]
            for r in rows
        ],
    )


def controls(data):
    return table(
        ["CPU engine", "Valid top-1", "Within 2 Å", "Errors", "Mean s", "Median s", "P95 s"],
        [
            [name(r.key), r.recovery, r.near, r.errors, f"{r.mean:.3f}", f"{r.median:.3f}", f"{r.p95:.3f}"]
            for r in sorted((data[k] for k in CONTROLS), key=accuracy_order)
        ],
    )


def panels(groups):
    names = ("original", "added", "cross", "apo", "posebusters", "unique")
    header = ["CPU engine", "Pocket input"]
    for p, title_ in zip(
        names, ("Original", "Added", "Cross-docks", "Apo", "Redocks", "Filtered"), strict=True
    ):
        header.append(f"{title_} ({groups[p]['w1'].n:,})")
    return table(
        header,
        [
            [name(r.key), label(r.key), *(groups[p][r.key].hits for p in names)]
            for r in first_rows(groups["main"])
        ],
    )


def paired(study, subset, contrasts, repeats=10000):
    cases = {k: study.cases[k] for k in study.subsets[subset]}
    pairs = [(study.values[left], study.values[right]) for left, right in contrasts]
    bands = intervals(cases, pairs, repeats=repeats)
    for (before, after), (lo, hi) in zip(pairs, bands, strict=True):
        won = sum(after[k].hit and not before[k].hit for k in cases)
        lost = sum(before[k].hit and not after[k].hit for k in cases)
        yield [won, lost, f"{100 * (won - lost) / len(cases):+.1f}", f"{lo:+.1f} to {hi:+.1f}"]


def effect(study, groups, repeats):
    rows = []
    settings = [(key + SUFFIX, key) for key in reversed(DEFAULTS)]
    ref = groups["occupied"]
    for (b, g), cells in zip(settings, paired(study, "occupied", settings, repeats), strict=True):
        rows.append([name(g), ref[b].recovery, ref[g].recovery, *cells])
    return table(
        ["Trim profile", "Box only", "Reference", "Gained", "Lost", "Change (pp)", "95% interval (pp)"], rows
    )


def comparisons(study, repeats):
    contrasts = [(other, deep) for deep in ("w1", "w1-box") for other in CONTROLS]
    rows = [
        [label(deep), name(other), *values]
        for (other, deep), values in zip(contrasts, paired(study, "main", contrasts, repeats), strict=True)
    ]
    return table(
        ["Trim Deep input", "Compared with", "Gained", "Lost", "Change (pp)", "95% interval (pp)"], rows
    )


def headline(groups):
    used = groups["occupied"]
    box, ref = used["w1-box"], used["w1"]
    data = groups["main"]
    probe, gnina = data["w1-box"], data["GNINA default"]
    return (
        f"On {box.n:,} cross-docks with the same search boxes, **Trim Deep recovered "
        f"{ref.hits:,} valid first poses ({ref.percent:.1f}%) with the reference ligand "
        f"and {box.hits:,} ({box.percent:.1f}%) with the box alone**. "
        f"That’s {ref.hits - box.hits:,} additional recoveries.\n\n"
        f"Across all {probe.n:,} cases, box-only Trim Deep recovered **{probe.percent:.1f}%** "
        f"in **{probe.mean:.2f} seconds** per case on average. GNINA default recovered "
        f"{gnina.percent:.1f}% in {gnina.mean:.2f} seconds."
    )


def compact(groups):
    return [headline(groups), cpu_table(groups), dataset_table(groups)]


def report(study, groups, *, repeats=10000):
    data = groups["main"]
    r = data["w1"]
    m = study.config
    return (
        "\n\n".join(
            [
                "# Trim CPU results",
                "[Protocol and reproduction](README.md) · [CSV with all settings and subsets](comparison.csv) · "
                "[Per-case evidence](evidence/manifest.json) · [Independent CPU results](https://github.com/slavanaprienko/docking-benchmarks)",
                headline(groups),
                "## Default profiles and other engines",
                "Every workflow starts with the same receptor, starting query conformer and pocket definition for a case. "
                "Box-only commands receive the center and edge lengths. Reference-guided commands also use the "
                "co-crystallized reference ligand where available. On the 543 cases without one, both modes use the box alone.",
                cpu_table(groups),
                "We requested up to nine poses and scored the first. A hit requires symmetry-aware heavy-atom RMSD ≤2 Å "
                "and all 20 PoseBusters checks on that same pose, before any separate relaxation. "
                "Every failure counts as a miss.",
                f"Accuracy covers {r.n:,} cases. Time statistics cover the same {r.timed:,} launches per setting, "
                "including timeouts. Six inputs failed preparation for at least one program before timing began. "
                "Each command used one pinned logical CPU and included startup, in-command preparation, search, "
                "ranking and file output. External file conversion and scoring were outside the clock.",
                f"Trim ran on an {m['processor']} with {len(m['lanes'])} concurrent single-threaded workers. "
                "The external timings come from a separate run on an AMD EPYC 9575F with 32 workers. "
                "These measurements describe the tested machines. Load and CPU scheduling can change absolute times.",
                "## Valid first poses by benchmark",
                "The best count for each benchmark among the defaults and the external engines appears in bold. "
                "PoseX-CD, Wierbowski and Tide each combine the original cases and the additions.",
                dataset_table(groups),
                "## Effect of the reference ligand",
                "These 2,229 cross-docks each have a different ligand bound to the receptor. Both runs use identical "
                "boxes. Gained means only the guided command succeeded. Lost means only the box-only command succeeded. "
                "Changes and intervals are in percentage points (pp).",
                effect(study, groups, repeats),
                "![Valid first-pose recovery by profile on the paired cross-docks](reference.svg)",
                "## Paired comparisons",
                "These differences include all 2,772 cases. Gained and lost count cases where exactly one command succeeded, "
                "from Trim’s perspective. The intervals in both tables resample whole receptor groups within each benchmark "
                f"{repeats:,} times with seed 17, preserving the benchmark weights. An interval spanning zero "
                "is consistent with no difference. We used these panels during development, so the intervals are descriptive.",
                comparisons(study, repeats),
                "## Search budgets",
                "The fraction sets the initial native search effort. Startup, preparation and ranking have separate costs. "
                "A setting lies on the observed frontier when no other measured Trim setting in that mode is as fast "
                "and as accurate with a strict improvement in either measure. Use `./bin/docking profiles --frontier` "
                "to see those settings or `--max-mean 3` to filter by mean time.",
                "### Box only",
                budgets(data, BOX),
                "### Reference ligand when available",
                budgets(data, REFERENCE),
                "### External CPU engines",
                controls(data),
                "## Original and added cases",
                "All values are valid first-pose counts. Original and added cases partition the full dataset. "
                "The apo subset is part of cross-docking. The filtered subset keeps one case per current input, "
                "omitting eight retired structures and five repeated inputs. The headline includes all 13.",
                panels(groups),
                "Use `./bin/docking profiles --all --panel added` to restrict both recovery and timings to the additions. "
                "The [CSV](comparison.csv) also separates the individual panels, flexible queries and the human and "
                "nonhuman PoseX-CD additions.",
            ]
        )
        + "\n"
    )
