"""Generate the release tables from the CPU ledgers, including the frozen Trim study."""

from argparse import ArgumentParser
import csv

from benchmarks.box.report import registration
from benchmarks.pareto.study import require
from benchmarks.trim.config import DEFAULTS, SUFFIX
from .landfall import trim_box
from .report import HERE, studies
from .standings import FAMILIES, table


ROOT = HERE.parents[1]
PANELS = (
    "astex",
    "posex-combined",
    "wierbowski-combined",
    "tide-combined",
    "posebusters",
)
FEATURED = ("lanyard", "lugwall", "sprit", "shoal")


def tables():
    cases = registration()
    records = table(studies(HERE / "evidence"), HERE / "weights")
    with (HERE.parent / "trim/comparison.csv").open(newline="") as f:
        prior = {(r["panel"], r["setting"]): r for r in csv.DictReader(f)}
    rows = []
    for row in records:
        key = row["method"]
        if key.endswith("/first"):
            profile = key.removesuffix("/first")
            if profile not in FEATURED:
                continue
            key = f"Plumbline {profile.capitalize()}"
        rows.append(dict(row, name=key))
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
                processor=cpu,
                mean_s=float(record["mean_s"]),
                median_s=float(record["median_s"]),
                **hits,
            )
        )
    require(len(rows) == len(FEATURED) + len(DEFAULTS) + 5, "Missing release results")
    rows.sort(key=lambda x: (-x["valid"], x["mean_s"]))
    timing = [
        "| Box-only CPU method | Valid first poses | Recovery | Mean s | Median s | AMD EPYC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    panels = [
        "| Box-only CPU method | Astex 1,112 | PoseX-CD 926 | Wierbowski 356 | Tide 70 | PoseBusters 308 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        label = row["name"]
        cpu = row["processor"].split("EPYC ")[1].split()[0]
        n = row["valid"]
        timing.append(
            f"| {label} | {n:,} | {100 * n / len(cases):.1f}% | {row['mean_s']:.2f} | {row['median_s']:.2f} | {cpu} |"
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
    dest = ROOT / "README.md"
    args = p.parse_args()
    original = dest.read_text()
    updated = render(original, tables())
    if args.check:
        require(updated == original, "Stale results in README.md")
    else:
        dest.write_text(updated)
