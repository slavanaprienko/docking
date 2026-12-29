"""Rebuild the release comparison and export one row per panel and CPU method."""

import argparse
import csv
from pathlib import Path

from research.tributary.kit import load
from .external.tables import LABELS, METHODS, PANELS, render_table

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"


def test_table():
    def tasks(study):
        path = HERE.parent / study / "evidence/release/report.json"
        return load(path)["result"]["tasks"]

    truss, jade = tasks("keystone"), tasks("rapids")
    lines = [
        "| Headwaters 1.0 test | Protein groups | Truss | Jade | Truss group mean (95% interval) | Jade group mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task, label in (("cross", "Cross-docking"), ("redock", "Redocking")):
        a, b = truss[task], jade[task]
        if (a["cases"], a["groups"]) != (b["cases"], b["groups"]):
            raise ValueError("Different release denominators")
        lo, hi = a["family_macro_95"]
        lines.append(
            f"| {label} | {a['groups']} | **{a['valid_2A']}/{a['cases']}** | "
            f"{b['valid_2A']}/{b['cases']} | **{a['family_macro_2A']:.2%}** "
            f"({100 * lo:.2f}–{hi:.2%}) | {b['family_macro_2A']:.2%} |"
        )
    return "\n".join(lines)


def validate(study):
    if (
        study["labels"] != list(LABELS)
        or study["methods"] != list(METHODS)
        or set(study["panels"]) != set(PANELS)
    ):
        raise ValueError("Different methods or panels")


def comparison(study):
    validate(study)
    result = []
    for name, label in PANELS.items():
        panel = study["panels"][name]
        best = max(panel["hits"])
        rates = [
            f"**{v:.1%}**" if n == best else f"{v:.1%}"
            for v, n in zip(panel["rate"], panel["hits"], strict=True)
        ]
        result.append([label, f"{panel['cases']:,}", *rates])
    return render_table(["Panel", "Cases", *LABELS], result)


def rows(report):
    validate(report)
    for name, label in PANELS.items():
        q = report["panels"][name]
        for j, engine in enumerate(report["labels"]):
            t = q["timing_common"][j]
            yield dict(
                panel=label,
                task="redocking"
                if name in {"posebusters", "redocking"}
                else "cross-docking",
                method=engine,
                cases=q["cases"],
                groups=q["groups"],
                geometric_2A=q["geometry"][j],
                valid_2A=q["hits"][j],
                valid_1A=q["within_1"][j],
                failures=q["failures"][j],
                case_fraction=q["rate"][j],
                case_low_95=q["interval"][j][0],
                case_high_95=q["interval"][j][1],
                group_fraction=q["macro"][j],
                group_low_95=q["macro_interval"][j][0],
                group_high_95=q["macro_interval"][j][1],
                truss_only=q["gained"][j],
                other_only=q["lost"][j],
                truss_minus_method=q["delta"][j],
                paired_low_95=q["delta_interval"][j][0],
                paired_high_95=q["delta_interval"][j][1],
                truss_minus_method_groups=q["delta_macro"][j],
                paired_group_low_95=q["delta_macro_interval"][j][0],
                paired_group_high_95=q["delta_macro_interval"][j][1],
                timing_cases=t["n"],
                mean_s=t["mean"],
                median_s=t["median"],
                cpu="AMD EPYC "
                + {"truss": "9655P", "jade": "9754"}.get(report["methods"][j], "9575F"),
                simultaneous_commands=12
                if report["methods"][j] in ("truss", "jade")
                else 32,
            )


def export(report, dest):
    entries = list(rows(report))
    with dest.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(entries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--csv", type=Path, help="New CSV path for the seven external panels"
    )
    p.add_argument(
        "--check", action="store_true", help="Verify both tables in README.md"
    )
    args = p.parse_args()
    study = load(EVIDENCE / "external.json")
    table = comparison(study)
    if args.check:
        readme = (HERE.parents[1] / "README.md").read_text()
        if any(readme.count(t) != 1 for t in (test_table(), table)):
            p.error("Truss comparison is missing or out of date")
    elif not args.csv:
        print(test_table(), table, sep="\n\n")
    if args.csv:
        export(study, args.csv)
