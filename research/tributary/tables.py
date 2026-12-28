"""Render the validation tables from verified public results using only Python."""

import argparse
from itertools import combinations
from pathlib import Path

from .kit import load
from .validation.runner import MODELS

ROOT = Path(__file__).with_name("evidence")


def percent(x):
    return f"{x * 100:.1f}%"


def change(x):
    return f"{x * 100:+.1f}".replace("-", "−")


def interval(values, signed=False):
    if not values:
        return "one group"
    fmt = change if signed else percent
    return f"{fmt(values[0])} to {fmt(values[1])}"


def engine_table(record, task, brief=False, *, models=MODELS):
    rows = {k: record["methods"][k] for k in models}

    def result(name):
        return rows[name]["result"]["tasks"][task]

    first = result("rill")
    n, groups = first["cases"], first["groups"]
    label = {"cross": "cross-docking", "redock": "redocking"}[task]
    title = f"Headwaters {label} · {n} cases"
    columns = [title, f"Mean over {groups} groups", "Valid ≤2 Å", "Valid ≤1 Å"]
    if not brief:
        columns.extend(["Within 2 Å", "All checks passed", "Median s"])
    columns.append("Mean s")
    lines = ["| " + " | ".join(columns) + " |", "|---|" + "---:|" * (len(columns) - 1)]
    for m in sorted(models, key=lambda k: -result(k)["family_macro_2A"]):
        x = result(m)
        y = rows[m]["diagnostics"][task]
        t = rows[m]["timing_seconds"][task]
        if (x["cases"], x["groups"], t["n"]) != (n, groups, n):
            raise ValueError("Inconsistent rosters")
        macro = percent(x["family_macro_2A"])
        if not brief:
            macro += f" ({interval(x['family_macro_95'])})"
        values = [
            m.title(),
            macro,
            f"{x['valid_2A']} ({percent(x['valid_2A_rate'])})",
            str(x["valid_1A"]),
        ]
        if not brief:
            values.extend(
                [str(y["geometric_2A"]), str(y["valid"]), f"{t['median']:.2f}"]
            )
        values.append(f"{t['mean']:.2f}")
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def paired_table(record, *, comparisons=None):
    lines = [
        "| Change in method | Cross-docking wins | Losses | Difference in group means, points | Redocking difference, points |",
        "|---|---:|---:|---:|---:|",
    ]

    def effect(r):
        return (
            change(r["delta_family_macro"])
            + " ("
            + interval(r["delta_family_macro_95"], True)
            + ")"
        )

    if comparisons is None:
        comparisons = combinations(MODELS, 2)
    for a, b in comparisons:
        p = record["paired"][f"{a} to {b}"]
        c = p["cross"]
        lines.append(
            f"| {a.title()} → {b.title()} | {c['gained']} | {c['lost']} | "
            f"{effect(c)} | {effect(p['redock'])} |"
        )
    return "\n".join(lines)


def tables(record, brief=False):
    if brief:
        return engine_table(record, "cross", brief=True)
    return "\n\n".join(
        [engine_table(record, t) for t in ("cross", "redock")] + [paired_table(record)]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--brief", action="store_true")
    args = p.parse_args()
    print(tables(load(ROOT / "validation.json"), args.brief))
