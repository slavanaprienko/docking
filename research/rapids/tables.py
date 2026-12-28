"""Render comparable validation results without opening either set of predictions."""

import argparse
from pathlib import Path

from research.tributary.kit import load
from research.tributary.tables import engine_table, paired_table, percent, interval
from research.tributary.validation.runner import MODELS

ROOT = Path(__file__).resolve().parents[1]


def release_table():
    study = load(ROOT / "rapids/evidence/release/report.json")
    rows = [
        "| Task | Groups | Mean over groups (95% CI) | Valid ≤2 Å | Case rate (95% CI) | Valid ≤1 Å | Mean s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task, label in (("cross", "Cross-docking"), ("redock", "Redocking")):
        score = study["result"]["tasks"][task]
        clock = study["timing_seconds"][task]
        rows.append(
            f"| {label} | {score['groups']} | {percent(score['family_macro_2A'])} "
            f"({interval(score['family_macro_95'])}) | {score['valid_2A']}/{score['cases']} | "
            f"{percent(score['valid_2A_rate'])} ({interval(score['group_bootstrap_95'])}) | "
            f"{score['valid_1A']} | {clock['mean']:.2f} |"
        )
    return "\n".join(rows)


def tables(brief=False):
    earlier = load(ROOT / "tributary/evidence/validation.json")
    current = load(ROOT / "rapids/evidence/validation.json")
    models = {**earlier["methods"], "jade": current}
    for name, row in models.items():
        if any(
            row["result"][key] != current["result"][key]
            for key in ["suite", "evaluator", "role"]
        ):
            raise ValueError(f"Unmatched study for {name}")
    part = dict(methods=models, paired=current["paired"])
    if brief:
        return engine_table(part, "cross", True, models=models)
    return "\n\n".join(
        [engine_table(part, task, models=models) for task in ("cross", "redock")]
        + [paired_table(part, comparisons=[(m, "jade") for m in MODELS])]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--brief", action="store_true")
    which.add_argument("--release", action="store_true")
    args = parser.parse_args()
    print(release_table() if args.release else tables(args.brief))
