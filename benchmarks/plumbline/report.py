"""Build the complete Markdown results tables from the verified ledgers."""

from argparse import ArgumentParser
from pathlib import Path

from benchmarks.pareto.study import require
from .__main__ import MEASURED
from .compare import summary
from .flexibility import BANDS
from .resolution import CUTOFFS, thresholds
from .standings import FAMILIES, table

HERE = Path(__file__).parent
REPORT = HERE / "RESULTS.md"
README = HERE / "README.md"
FEATURED = ("leyden", "lugwall", "sprit")
SELECTED = ("lanyard", "jibwall", "sound", "safeguard", "shoal", "skiff", "dory")


def studies(evidence):
    return sorted(
        f.with_name(f.name.removesuffix(".times.csv.gz"))
        for f in evidence.glob("*.times.csv.gz")
    )


def name(row):
    key = row["method"]
    return "`" + key[:-6] + "`" if key.endswith("/first") else key


def receptor_groups(rows, cases, contrasts):
    leader = next(row for row in rows if row["method"] in contrasts)
    key = leader["method"]
    label = name(leader)
    ref = "GNINA default"
    lines = [
        "### How much does the size of each receptor group matter?",
        "",
        f"For {label}, the profile with the most hits overall, the first difference "
        f"gives every case equal weight. The second averages differences in recovery "
        f"rates across receptor groups. Both compare with {ref} in percentage points. "
        "Group wins and losses count groups with more or fewer valid first poses. "
        "The last three rows overlap.",
        "",
        f"| Subset | Cases | {label} | GNINA | Per case | Per group | Groups | Won | Lost | Tied |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    change = contrasts[key]
    for subset in (*FAMILIES, "independent", "cross-docking", "all"):
        ours, theirs = cases[key][subset], cases[ref][subset]
        data = change if subset == "all" else change["by_stratum"][subset]
        n = ours["n"]
        win, lost = data["positive_groups"], data["negative_groups"]
        groups = data["groups"]
        delta = (ours["hit"] - theirs["hit"]) * 100 / n
        title = {
            "independent": "Independent pockets",
            "cross-docking": "All cross-docks",
            "all": "All cases",
        }.get(subset, subset)
        lines.append(
            f"| {title} | {n:,} | {ours['hit']:,} | {theirs['hit']:,} "
            f"| {delta:+.2f} | {data['group_mean_pp']:+.2f} "
            f"| {groups} | {win} | {lost} | {groups - win - lost} |"
        )
    return lines


def results(prefixes):
    standings = table(prefixes, HERE / "weights")
    files = [p.with_name(p.name + ".csv.gz") for p in prefixes]
    paired = summary(files, against="GNINA default", rotors=True)
    cases = paired["results"]
    differences = {v["method"]: v for v in paired["contrasts"]}
    require(set(differences) == {k + "/first" for k in MEASURED}, "Missing profile")
    for row in standings:
        data = cases[row["method"]]
        require(
            data["original"]["n"] == 2094
            and data["extension"]["n"] == 678
            and data["original"]["hit"] + data["extension"]["hit"] == row["valid"]
            and data["cross-docking"]["hit"] == row["cross_docking"]
            and data["independent"]["hit"] == row["independent"],
            "Inconsistent partition",
        )
    return standings, cases, differences


def overview(text, rows):
    """Keep the short table in the README tied to the verified ledger too."""
    start = text.index("| CPU method |")
    stop = text.index("\n\n", start)
    lines = text[start:stop].splitlines()[:2]
    chosen = {*FEATURED, *SELECTED}
    require(chosen.issubset(MEASURED), "Unmeasured profile in overview")
    for row in rows:
        method = row["method"]
        if method.endswith("/first"):
            key = method.removesuffix("/first")
            if key not in chosen:
                continue
            method = key.capitalize()
            if key in FEATURED:
                method = f"**{method}**"
        parameters = row["coefficients"] + row["settings"] or "Control"
        counts = " | ".join(f"{row[k]:,}" for k in FAMILIES)
        lines.append(
            f"| {method} | {parameters} | {row['valid']:,} "
            f"({100 * row['valid'] / 2772:.1f}%) | {row['mean_s']:.2f} | {counts} |"
        )
    require(len(lines) == len(chosen) + 7, "Missing overview row")
    return text[:start] + "\n".join(lines) + text[stop:]


def render(records=None):
    prefixes = studies(HERE / "evidence")
    rows, cases, differences = records if records is not None else results(prefixes)
    lines = [
        "# Box-only CPU results",
        "",
        "Each row is a complete run on the same 2,772 cases. The first pose must "
        "fall within 2 Å of the experimental pose and pass all 20 physical checks. "
        "Failures count as misses. The rows are sorted by valid recoveries, then by time.",
        "",
        "Use the name in the first column with [the example command](README.md#run-one-example). "
        "The five control rows come from the [frozen CPU comparison](../trim/COMPARISON.md).",
        "",
        "## Valid first poses",
        "",
        "| Method | Hits | Recovery | Mean seconds | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        counts = " | ".join(str(row[k]) for k in FAMILIES)
        lines.append(
            f"| {name(row)} | {row['valid']:,} | {100 * row['valid'] / 2772:.2f}% "
            f"| {row['mean_s']:.2f} | {counts} |"
        )
    lines.extend(
        [
            "",
            "## Original and additional cases",
            "",
            "The original and added columns sum to the total. The additions comprise 463 "
            "PoseX-CD, 178 Wierbowski and 37 Tide cases. The other columns describe overlapping "
            "subsets. The independent pockets use a different ligand to define the box. "
            "The apo cases use a mapped site and the redocks use the experimental query centroid.",
            "",
            "| Method | Original 2,094 | Added 678 | PoseX original 463 | PoseX added 463 | Cross-docks 2,464 | Independent 2,229 | Apo 235 | Redocks 308 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    columns = (
        "original",
        "extension",
        "panel/posex",
        "panel/posex-added",
        "cross-docking",
        "independent",
        "source/apo",
        "PoseBusters",
    )
    for row in rows:
        data = cases[row["method"]]
        values = " | ".join(f"{data[key]['hit']:,}" for key in columns)
        lines.append(f"| {name(row)} | {values} |")
    lines.extend(
        [
            "",
            "## Ligand flexibility",
            "",
            "The groups use the [strict RDKit count of rotatable bonds](flexibility.py) "
            "in each starting conformer. Each entry gives valid first poses and the "
            "corresponding percentage. These groups also differ in ligand size, target mix "
            "and task difficulty. Differences between columns do not isolate the effect of flexibility.",
            "",
            "| Method | 0–3 bonds (941) | 4–7 bonds (1,392) | 8+ bonds (439) |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in rows:
        data = cases[row["method"]]
        bins = [data["rotors/" + k] for k in BANDS]
        require(
            [v["n"] for v in bins] == [941, 1392, 439]
            and sum(v["hit"] for v in bins) == row["valid"],
            "Incorrect flexibility breakdown",
        )
        cells = " | ".join(
            f"{v['hit']:,} ({100 * v['hit'] / v['n']:.1f}%)" for v in bins
        )
        lines.append(f"| {name(row)} | {cells} |")
    counts = thresholds([p.with_name(p.name + ".csv.gz") for p in prefixes])
    lines.extend(
        [
            "",
            "## How close is the first pose?",
            "",
            "Every column uses the same first pose, the same 20 physical checks and the "
            "same 2,772 cases. Only the RMSD threshold changes. The primary endpoint "
            "remains 2 Å. A tighter tolerance can give a different ordering.",
            "",
            "| Method | " + " | ".join(f"≤ {t:g} Å" for t in CUTOFFS) + " |",
            "|---|" + "---:|" * len(CUTOFFS),
        ]
    )
    for row in rows:
        values = counts[row["method"]]
        require(values[CUTOFFS.index(2.0)] == row["valid"], "Inconsistent RMSD table")
        cells = " | ".join(f"{v:,}" for v in values)
        lines.append(f"| {name(row)} | {cells} |")
    lines.extend(
        [
            "",
            "## Paired comparison with GNINA default",
            "",
            "A win means that the method recovered the first pose and GNINA missed it. "
            "A loss is the reverse. The difference gives each case equal weight. "
            "The 95% intervals use 10,000 paired bootstrap draws of receptor groups "
            "within each benchmark. The last column gives each receptor group equal "
            "weight across the whole panel. All differences are in percentage points.",
            "",
            "| Method | Wins | Losses | Difference | 95% interval | Group mean difference |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if row["method"] in differences:
            d = differences[row["method"]]
            lo, hi = d["ci95_pp"]
            lines.append(
                f"| {name(row)} | {d['wins']} | {d['losses']} | {d['delta_pp']:+.2f} "
                f"| {lo:+.2f} to {hi:+.2f} | {d['group_mean_pp']:+.2f} |"
            )
    lines.extend(
        [
            "",
            "These benchmarks informed development. Intervals describe the observed "
            "comparisons without adjustment for the number of configurations tried.",
            "",
            *receptor_groups(rows, cases, differences),
            "",
            "## Cost and physical checks",
            "",
            "Each job used one CPU thread. Timings cover the complete command on the "
            "2,766 cases with clocks for all controls. The hosts and concurrent loads "
            "differed. Compare times with those differences in mind. "
            "The [parameter count](ARCHITECTURE.md#what-counts-toward-the-limit) includes "
            "fitted coefficients and numerical decision settings. External controls follow "
            "their own conventions. The last column counts first poses within 2 Å that "
            "failed one or more physical checks.",
            "",
            "| Method | Parameters | EPYC CPU | Median seconds | 95th percentile | Within 2 Å | Failed checks |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        count = (row["coefficients"] + row["settings"]) or "Control"
        cpu = row["processor"].split("EPYC ")[-1].split()[0]
        lines.append(
            f"| {name(row)} | {count} | {cpu} | {row['median_s']:.2f} "
            f"| {row['p95_s']:.2f} | {row['near']:,} | {row['invalid_near']} |"
        )
    links = " · ".join(f"[{p.name}](evidence/{p.name}.json)" for p in prefixes)
    lines.extend(
        [
            "",
            "## Reproduce the tables",
            "",
            links,
            "",
            "Run `python -m benchmarks.plumbline.report --check` from the repository "
            "root to verify the inputs and compare every table with its [source data](evidence). "
            "The [protocol](PROTOCOL.md) explains how to rerun the experiments.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    records = results(studies(HERE / "evidence"))
    content = render(records)
    previous = README.read_text()
    brief = overview(previous, records[0])
    if args.check:
        require(REPORT.read_text() == content, "Results changed")
        require(previous == brief, "README results changed")
    else:
        REPORT.write_text(content)
        if previous != brief:
            README.write_text(brief)
