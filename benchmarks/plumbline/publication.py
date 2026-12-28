"""Generate the release tables from the CPU ledgers, including the frozen Trim study."""

from argparse import ArgumentParser
import csv
from pathlib import Path

from benchmarks.box.report import registration
from benchmarks.pareto.study import require
from benchmarks.trim.config import DEFAULTS, SUFFIX
from .landfall import trim_box
from .report import HERE, studies
from .resolution import CUTOFFS, thresholds
from .standings import FAMILIES, table


ROOT = HERE.parents[1]
PANELS = (
    "astex",
    "posex-combined",
    "wierbowski-combined",
    "tide-combined",
    "posebusters",
)
FEATURED = ("leyden", "lanyard", "lugwall", "sprit", "shoal")


def tables(csv_path=None):
    cases = registration()
    prefixes = studies(HERE / "evidence")
    records = table(prefixes, HERE / "weights")
    cutoffs = thresholds([p.with_name(p.name + ".csv.gz") for p in prefixes])
    with (HERE.parent / "trim/comparison.csv").open(newline="") as f:
        prior = {(r["panel"], r["setting"]): r for r in csv.DictReader(f)}
    rows = []
    for row in records:
        key = row["method"]
        if key.endswith("/first"):
            profile = key.removesuffix("/first")
            key = f"Plumbline {profile.capitalize()}"
        precise = cutoffs[row["method"]][CUTOFFS.index(1.0)]
        rows.append(dict(row, name=key, precise=precise))
    for preset, (_, cpu, results) in zip(DEFAULTS, trim_box(cases), strict=True):
        key = preset + SUFFIX
        record = prior["main", key]
        require(record["reference_cases"] == "0", "Wrong Trim input")
        hits = {
            f: sum(r.valid for k, r in results.items() if cases[k].family == f)
            for f in FAMILIES
        }
        require(
            sum(hits.values()) == int(record["valid_top1"])
            and list(hits.values())
            == [int(prior[p, key]["valid_top1"]) for p in PANELS],
            "Trim table differs from its archived predictions",
        )
        rows.append(
            dict(
                name=record["engine"],
                valid=sum(hits.values()),
                precise=sum(r.precise for r in results.values()),
                near=sum(r.near for r in results.values()),
                independent=sum(
                    r.valid
                    for k, r in results.items()
                    if cases[k].site in {"independent", "occupied"}
                ),
                processor=cpu,
                mean_s=float(record["mean_s"]),
                median_s=float(record["median_s"]),
                p95_s=float(record["p95_s"]),
                **hits,
            )
        )
    rows.sort(key=lambda x: (-x["valid"], x["mean_s"]))
    if csv_path is not None:
        with csv_path.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "method",
                    "cases",
                    "valid_2A",
                    "valid_2A_percent",
                    "valid_1A",
                    "valid_1A_percent",
                    "within_2A",
                    "invalid_within_2A",
                    "cross_docking",
                    "independent",
                    *FAMILIES,
                    "common_timed",
                    "mean_s",
                    "median_s",
                    "p95_s",
                    "processor",
                    "plumbline_coefficients",
                    "plumbline_settings",
                ]
            )
            for row in rows:
                n, m = row["valid"], row["precise"]
                writer.writerow(
                    [
                        row["name"],
                        len(cases),
                        n,
                        round(100 * n / len(cases), 3),
                        m,
                        round(100 * m / len(cases), 3),
                        row["near"],
                        row["near"] - n,
                        n - row["PoseBusters"],
                        row["independent"],
                        *(row[k] for k in FAMILIES),
                        2766,
                        *(round(row[k], 4) for k in ("mean_s", "median_s", "p95_s")),
                        row["processor"],
                        row.get("coefficients", ""),
                        row.get("settings", ""),
                    ]
                )
    rows = [
        r
        for r in rows
        if not r["name"].startswith("Plumbline ")
        or r["method"].removesuffix("/first") in FEATURED
    ]
    require(len(rows) == len(FEATURED) + len(DEFAULTS) + 5, "Missing release results")
    timing = [
        "| Box-only CPU method | Valid ≤2 Å | Valid ≤1 Å | Mean s | Median s | AMD EPYC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    panels = [
        "| Box-only CPU method | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        label = row["name"]
        if label == "Plumbline Leyden":
            label = "**Plumbline Leyden**"
        cpu = row["processor"].split("EPYC ")[1].split()[0]
        n = row["valid"]
        strict = row["precise"]
        timing.append(
            f"| {label} | {n:,} ({100 * n / len(cases):.1f}%) "
            f"| {strict:,} ({100 * strict / len(cases):.1f}%) "
            f"| {row['mean_s']:.2f} | {row['median_s']:.2f} | {cpu} |"
        )
        panels.append(
            f"| {label} | " + " | ".join(str(row[f]) for f in FAMILIES) + " |"
        )
    guided = [
        "| Trim profile | Box only | Mean s | Reference when available | Mean s |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in reversed(DEFAULTS):
        cells = [prior["main", key]["engine"]]
        for suffix in (SUFFIX, ""):
            r = prior["main", key + suffix]
            require(
                int(r["reference_cases"]) == (0 if suffix else 2229),
                "Trim inputs changed",
            )
            cells.extend(
                [
                    f"{int(r['valid_top1']):,} ({float(r['valid_percent']):.1f}%)",
                    f"{float(r['mean_s']):.2f}",
                ]
            )
        guided.append("| " + " | ".join(cells) + " |")
    return {
        name: "\n".join(lines)
        for name, lines in (("timing", timing), ("panels", panels), ("guided", guided))
    }


def render(source, sections):
    for name, body in sections.items():
        opening, closing = f"<!-- {name} -->", f"<!-- /{name} -->"
        require(
            source.count(opening) == source.count(closing) == 1, f"Missing {name} table"
        )
        left, rest = source.split(opening)
        _, right = rest.split(closing)
        source = left + opening + "\n\n" + body + "\n\n" + closing + right
    return source


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--csv", type=Path, help="Write all box-only profiles and controls")
    dest = ROOT / "docs/cpu-comparison.md"
    args = p.parse_args()
    original = dest.read_text()
    updated = render(original, tables(args.csv))
    if args.check:
        require(updated == original, "Stale results in docs/cpu-comparison.md")
    else:
        dest.write_text(updated)
