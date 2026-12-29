"""Make the Headwaters test and historical CPU tables from the published records."""

import argparse
import csv
import io
from pathlib import Path

from research.keystone.external.tables import (
    PANELS,
    comparison,
    format_cells,
    pct,
    render_table,
)
from research.tributary.kit import load
from research.tributary.verify import check
from ..receipt import FOLDER, TRUSS
from .stats import LABELS, METHODS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEST = {"cross": "Cross-docking", "redock": "Redocking"}
CONTROLS = (TRUSS, TRUSS.parents[1] / "rapids/evidence")


def test_table():
    records = [
        load(d / "release/report.json")["result"]["tasks"] for d in (FOLDER, *CONTROLS)
    ]
    rows = []
    for task, label in TEST.items():
        measures = [r[task] for r in records]
        n, g = measures[0]["cases"], measures[0]["groups"]
        check(
            all((v["cases"], v["groups"]) == (n, g) for v in measures),
            "test comparison",
        )
        best_count = max(v["valid_2A"] for v in measures)
        best_rate = max(v["family_macro_2A"] for v in measures)
        hits, rates = [], []
        for m in measures:
            count = f"{m['valid_2A']}/{n}"
            rate = f"{m['family_macro_2A']:.2%}"
            hits.append(f"**{count}**" if m["valid_2A"] == best_count else count)
            rates.append(f"**{rate}**" if m["family_macro_2A"] == best_rate else rate)
        rows.append([label, g, *hits, *rates])
    return render_table(
        [
            "Headwaters test",
            "Groups",
            *LABELS[:3],
            *(name + " mean" for name in LABELS[:3]),
        ],
        rows,
    )


def test_intervals():
    rows = []
    for name, folder in zip(LABELS, (FOLDER, *CONTROLS)):
        r = load(folder / "release/report.json")
        for task, label in TEST.items():
            m = r["result"]["tasks"][task]
            t = r["timing_seconds"][task]

            def rate(field, limits):
                low, high = m[limits]
                return f"{m[field]:.2%} [{low:.2%}, {high:.2%}]"

            rows.append(
                [
                    name,
                    label,
                    m["valid_2A"],
                    m["valid_1A"],
                    rate("valid_2A_rate", "group_bootstrap_95"),
                    rate("family_macro_2A", "family_macro_95"),
                    f"{t['mean']:.2f}",
                    f"{t['median']:.2f}",
                ]
            )
    return render_table(
        [
            "Engine",
            "Task",
            "Valid ≤2 Å",
            "Valid ≤1 Å",
            "Case rate [95%]",
            "Group mean [95%]",
            "Mean s",
            "Median s",
        ],
        rows,
    )


def grid(report, field):
    check(
        report["methods"] == list(METHODS)
        and report["labels"] == list(LABELS)
        and report["panels"].keys() == PANELS.keys(),
        "CPU table methods or panels",
    )
    column = {"rate": "Cases", "brief": "Cases", "macro": "Groups", "mean": "Timed"}[
        field
    ]
    rows = []
    for key, title in PANELS.items():
        results = report["panels"][key]
        count = {
            "Cases": results["cases"],
            "Groups": results["groups"],
            "Timed": results["timing_common"][0]["n"],
        }[column]
        if field == "brief":
            best = max(results["hits"])
            values = [
                f"**{pct(v)}**" if n == best else pct(v)
                for n, v in zip(results["hits"], results["rate"], strict=True)
            ]
        else:
            values = list(format_cells(results, field))
        rows.append([title, f"{count:,}", *values])
    return render_table(["Panel", column, *LABELS], rows)


def paired(report, other):
    j = METHODS.index(other)
    rows = []
    for key, label in PANELS.items():
        data = report["panels"][key]
        rows.append(
            [
                label,
                data["gained"][j],
                data["lost"][j],
                comparison(data, j),
                comparison(data, j, True),
            ]
        )
    return render_table(
        [
            "Panel",
            "Saros only",
            LABELS[j] + " only",
            "Case change in points",
            "Group change in points",
        ],
        rows,
    )


def details(report):
    text = []
    for key, label in PANELS.items():
        data = report["panels"][key]
        rows = []
        for j, name in enumerate(LABELS):
            t = data["timing_common"][j]
            rows.append(
                [
                    name,
                    data["geometry"][j],
                    data["hits"][j],
                    data["within_1"][j],
                    data["failures"][j],
                    " to ".join(pct(p) for p in data["interval"][j]),
                    f"{t['mean']:.2f}",
                    f"{t['median']:.2f}",
                ]
            )
        text.append(f"### {label} · {data['cases']:,} cases")
        text.append(
            render_table(
                [
                    "CPU method",
                    "Within 2 Å",
                    "Valid ≤2 Å",
                    "Valid ≤1 Å",
                    "Failures",
                    "Case rate, 95% interval",
                    "Mean s",
                    "Median s",
                ],
                rows,
            )
        )
    return "\n\n".join(text)


def csv_data(study):
    data = io.StringIO()
    out = csv.writer(data, lineterminator="\n")
    out.writerow(
        [
            "panel",
            "task",
            "engine",
            "cases",
            "groups",
            "geometric_2A",
            "valid_2A",
            "valid_1A",
            "failures",
            "case_fraction",
            "case_low",
            "case_high",
            "group_fraction",
            "group_low",
            "group_high",
            "saros_only",
            "other_only",
            "saros_minus_other",
            "paired_low",
            "paired_high",
            "saros_minus_other_groups",
            "paired_group_low",
            "paired_group_high",
            "timed",
            "mean_seconds",
            "median_seconds",
        ]
    )
    for key, label in PANELS.items():
        q = study["panels"][key]
        task = "redocking" if key in ("posebusters", "redocking") else "cross-docking"
        for j, name in enumerate(LABELS):
            timing = q["timing_common"][j]
            out.writerow(
                [
                    label,
                    task,
                    name,
                    q["cases"],
                    q["groups"],
                    q["geometry"][j],
                    q["hits"][j],
                    q["within_1"][j],
                    q["failures"][j],
                    q["rate"][j],
                    *q["interval"][j],
                    q["macro"][j],
                    *q["macro_interval"][j],
                    q["gained"][j],
                    q["lost"][j],
                    q["delta"][j],
                    *q["delta_interval"][j],
                    q["delta_macro"][j],
                    *q["delta_macro_interval"][j],
                    timing["n"],
                    timing["mean"],
                    timing["median"],
                ]
            )
    return data.getvalue()


def documents(data):
    return {
        ROOT / "README.md": [test_table(), grid(data, "brief")],
        HERE.parent / "README.md": [test_intervals()],
        HERE / "README.md": [
            grid(data, "rate"),
            grid(data, "macro"),
            grid(data, "mean"),
            paired(data, "truss"),
            paired(data, "ensemble"),
            details(data),
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--csv", type=Path, help="Export all 56 rows to a new file")
    args = p.parse_args()
    data = load(FOLDER / "external.json")
    output = csv_data(data)
    if args.check:
        for path, tables in documents(data).items():
            body = path.read_text()
            check(
                all(body.count(t) == 1 for t in tables),
                f"tables in {path.relative_to(ROOT)}",
            )
        check((HERE / "panels.csv").read_bytes() == output.encode(), "historical CSV")
        print("Verified the release test and CPU comparisons in all three documents.")
    elif not args.csv:
        for tables in documents(data).values():
            print(*tables, sep="\n\n")
    if args.csv:
        with args.csv.open("x", encoding="utf8", newline="") as out:
            out.write(output)


if __name__ == "__main__":
    main()
