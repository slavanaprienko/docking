"""Produce an offline report with switchable controls and paired group intervals."""

import argparse
from html import escape
import json
from pathlib import Path

from research.tributary.kit import load
from .audit import PANELS
from .stats import LABELS


def render(folder):
    report = load(folder / "external.json")
    panels = {}
    for name, (title, _, _) in PANELS.items():
        source = report["panels"][name]
        panels[name] = {
            "title": title,
            **{
                k: source[k]
                for k in (
                    "cases",
                    "groups",
                    "hits",
                    "rate",
                    "macro",
                    "delta",
                    "delta_interval",
                    "delta_macro",
                    "delta_macro_interval",
                    "timing_common",
                    "gained",
                    "lost",
                )
            },
        }
    data = json.dumps(
        panels, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    headwaters = []
    for role, record in (
        ("Test", "release/report.json"),
        ("Validation", "validation.json"),
    ):
        doc = load(folder / record)
        for key, task in [("cross", "Cross-docking"), ("redock", "Redocking")]:
            row = doc["result"]["tasks"][key]
            clock = doc["timing_seconds"][key]
            lo, hi = row["family_macro_95"]
            headwaters.append(
                f"<tr><th scope='row'>{role} · {task}</th>"
                f"<td>{row['groups']}</td><td><strong>{row['family_macro_2A']:.1%}</strong>"
                f"<small>{lo:.1%} to {hi:.1%}</small></td>"
                f"<td>{row['valid_2A']}/{row['cases']}<small>{row['valid_2A_rate']:.1%}</small></td>"
                f"<td>{row['valid_1A']}</td><td>{clock['mean']:.2f} s</td></tr>"
            )
    options = "".join(
        f"<option value='{i}'>{escape(name)}</option>"
        for i, name in enumerate(LABELS)
        if i
    )
    page = Path(__file__).with_name("report.html.in").read_text()
    return (
        page.replace("@@ROWS@@", "".join(headwaters))
        .replace("@@OPTIONS@@", options)
        .replace("@@DATA@@", data.replace("<", "\\u003c"))
        .replace("@@HASH@@", report["archive"])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    with a.destination.open("x", encoding="utf-8") as out:
        out.write(render(Path(__file__).parents[1] / "evidence"))
