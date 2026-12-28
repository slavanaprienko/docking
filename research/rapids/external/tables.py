"""Generate the historical comparisons from the public, anonymous counts."""

from pathlib import Path
from research.tributary.kit import load
from research.tributary.tables import change, interval, percent
from .audit import PANELS


def cell(rate, bounds, signed=False):
    v = change(rate) if signed else percent(rate)
    return f"{v} ({interval(bounds, signed)})"


def row(fields):
    return "| " + " | ".join(map(str, fields)) + " |"


def grid(head, body):
    return "\n".join(
        [row(head), "|---" + "|---:" * (len(head) - 1) + "|", *map(row, body)]
    )


def tables(study):
    panels, labels = study["panels"], study["labels"]
    overview, paired, grouped, clocks, detail = [], [], [], [], []
    for name, (title, g, _) in PANELS.items():
        q = panels[name]
        n = q["cases"]
        overview.append(
            [title, n, *(f"{hits} ({percent(hits / n)})" for hits in q["hits"])]
        )
        i = study["methods"].index("ensemble")
        paired.append(
            [
                title,
                g,
                q["gained"][i],
                q["lost"][i],
                cell(q["delta"][i], q["delta_interval"][i], True),
            ]
        )
        grouped.append(
            [
                title,
                g,
                cell(q["macro"][0], q["macro_interval"][0]),
                cell(q["macro"][i], q["macro_interval"][i]),
                cell(q["delta_macro"][i], q["delta_macro_interval"][i], True),
            ]
        )
        t = q["timing_common"]
        clocks.append([title, t[0]["n"], *(f"{u['mean']:.2f}" for u in t)])
        rows = []
        for ix in sorted(range(len(labels)), key=lambda j: (-q["hits"][j], j)):
            rows.append(
                [
                    labels[ix],
                    q["geometry"][ix],
                    q["hits"][ix],
                    q["within_1"][ix],
                    q["failures"][ix],
                    cell(q["rate"][ix], q["interval"][ix]),
                    f"{t[ix]['mean']:.2f}",
                    f"{t[ix]['median']:.2f}",
                ]
            )
        detail.append(
            f"### {title} · {n:,} cases\n\n"
            + grid(
                [
                    "CPU method",
                    "Within 2 Å",
                    "Valid ≤2 Å",
                    "Valid ≤1 Å",
                    "Failures",
                    "Valid ≤2 Å (95% CI)",
                    "Mean s",
                    "Median s",
                ],
                rows,
            )
        )
    return dict(
        overview=grid(["Panel", "Cases", *labels], overview),
        paired=grid(
            [
                "Panel",
                "Groups",
                "Jade only",
                "GNINA default only",
                "Difference, points (95% CI)",
            ],
            paired,
        ),
        groups=grid(
            [
                "Panel",
                "Groups",
                "Jade (95% CI)",
                "GNINA default (95% CI)",
                "Difference, points (95% CI)",
            ],
            grouped,
        ),
        clocks=grid(["Panel", "Timed", *labels], clocks),
        details="\n\n".join(detail),
    )


if __name__ == "__main__":
    print(
        "\n\n".join(
            tables(load(Path(__file__).parents[1] / "evidence/external.json")).values()
        )
    )
