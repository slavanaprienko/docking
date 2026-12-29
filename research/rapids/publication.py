"""Generate the Jade release tables and a machine-readable comparison."""

import argparse
import csv
from pathlib import Path

from research.tributary.kit import load
from .external.audit import PANELS
from .external.tables import grid
from .tables import tables

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"


def comparison(study):
    rows = []
    for key, (label, _, _) in PANELS.items():
        data = study["panels"][key]
        rates = [
            data["rate"][study["methods"].index(k)]
            for k in ("jade", "ensemble", "vina", "qvina2")
        ]
        rows.append(
            [
                label,
                f"{data['cases']:,}",
                *(f"**{v:.1%}**" if v == max(rates) else f"{v:.1%}" for v in rates),
                f"{data['timing_common'][0]['mean']:.2f}",
            ]
        )
    return grid(
        [
            "Panel",
            "Cases",
            "Jade",
            "GNINA default",
            "Vina",
            "QuickVina 2",
            "Jade mean s",
        ],
        rows,
    )


def rows(report):
    for name, (label, _, sites) in PANELS.items():
        q = report["panels"][name]
        for j, engine in enumerate(report["labels"]):
            t = q["timing_common"][j]
            yield dict(
                panel=label,
                task="redocking" if "crystal-centered" in sites else "cross-docking",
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
                jade_only=q["gained"][j],
                other_only=q["lost"][j],
                jade_minus_method=q["delta"][j],
                paired_low_95=q["delta_interval"][j][0],
                paired_high_95=q["delta_interval"][j][1],
                jade_minus_method_groups=q["delta_macro"][j],
                paired_group_low_95=q["delta_macro_interval"][j][0],
                paired_group_high_95=q["delta_macro_interval"][j][1],
                timing_cases=t["n"],
                mean_s=t["mean"],
                median_s=t["median"],
                cpu="AMD EPYC 9754" if j == 0 else "AMD EPYC 9575F",
                simultaneous_commands=12 if j == 0 else 32,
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
    p.add_argument("--check", action="store_true", help="Verify the Jade tables in RESULTS.md")
    args = p.parse_args()
    study = load(EVIDENCE / "external.json")
    results = (comparison(study), tables(brief=True))
    if args.check:
        readme = (HERE / "RESULTS.md").read_text()
        if not all(readme.count(t) == 1 for t in results):
            p.error("Jade release tables are missing or out of date")
    elif not args.csv:
        print("\n\n".join(results))
    if args.csv:
        export(study, args.csv)
