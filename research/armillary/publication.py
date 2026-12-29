"""Regenerate the main Saros comparisons using only published summary files."""

import argparse
import csv
import math
from pathlib import Path

from research.tributary.kit import load
from research.tributary.verify import check
from . import receipt

HERE = Path(__file__).resolve().parent
TASKS = {"cross": "Cross-docking", "redock": "Redocking"}


def rows(data):
    header, *body = data
    cells = [header, ["---", *(["---:"] * (len(header) - 1))], *body]
    check(all(len(item) == len(header) for item in cells), "table width")
    return "\n".join("| " + " | ".join(item) + " |" for item in cells)


def change_in_points(estimate, low, high):
    def signed(value):
        digits = 3 if 0 < abs(value) < 0.005 else 2
        return f"{value:+.{digits}f}".replace("-", "−")

    return f"{signed(estimate)} [{signed(low)}, {signed(high)}]"


def validated(report):
    data = [
        [
            "Headwaters validation",
            "Groups",
            "Saros hits",
            "Truss hits",
            "Saros mean",
            "Truss mean",
            "Change in points (paired 95% interval)",
        ]
    ]
    for task, label in TASKS.items():
        current = report["result"]["tasks"][task]
        base = report["control"]["tasks"][task]
        pair = report["paired"][task]
        for field in ("cases", "groups"):
            check(current[field] == base[field] == pair[field], f"{task} {field}")
        n = current["cases"]
        gain = pair["delta_family_macro"]
        low, high = pair["delta_family_macro_95"]
        data.append(
            [
                label,
                str(current["groups"]),
                f"{current['valid_2A']}/{n}",
                f"{base['valid_2A']}/{n}",
                f"{current['family_macro_2A']:.2%}",
                f"{base['family_macro_2A']:.2%}",
                change_in_points(gain * 100, low * 100, high * 100),
            ]
        )
    return rows(data)


def timing(replay):
    check(
        replay["replayed"] == 4719
        and replay["comparisons"] == 250
        and not replay["smoke"]
        and replay["threads"] == 1,
        "complete standalone replay",
    )
    panels = replay["timings"]
    data = [
        [
            "Command",
            "Mean, 160 cases",
            "Median",
            "90th percentile",
            "Mean, one case per group",
        ]
    ]
    for key, n in [("random", 160), ("groups", 92)]:
        study = panels[key]
        low, high = study["interval"]
        ratio = study["saros"]["mean"] / study["truss"]["mean"]
        check(
            study["n"] == n
            and 0 < low <= high
            and math.isclose(study["ratio"], ratio, rel_tol=1e-12),
            "paired timing sample",
        )
    for name in ("saros", "truss"):
        a, b = (panels[k][name] for k in ("random", "groups"))
        for t in a, b:
            check(
                all(math.isfinite(t[k]) and t[k] > 0 for k in ("mean", "median", "p90"))
                and t["median"] <= t["p90"],
                "invocation times",
            )
        data.append(
            [
                name.title(),
                f"{a['mean']:.2f} s",
                f"{a['median']:.2f} s",
                f"{a['p90']:.2f} s",
                f"{b['mean']:.2f} s",
            ]
        )
    return rows(data)


def development(folder):
    with (folder / "study.csv").open(newline="") as stream:
        records = [r for r in csv.DictReader(stream) if r["kind"] == "prediction"]
    study = {(r["study"], r["method"]): r for r in records}
    chosen = load(folder / "selection.json")["selected"]
    winner = study[chosen["study"], chosen["method"]]
    match = study["hairspring-gemini", "majority.orc"]
    check(
        len(study) == len(records) == 2553
        and winner["gate"] == "True"
        and match == dict(winner, study=match["study"], method=match["method"]),
        "selected and repeated Saros configurations",
    )
    data = [
        [
            "Same 3,521 cross-docks",
            "Valid ≤2 Å",
            "Valid ≤1 Å",
            "Mean across 92 protein groups",
            "Change from Truss in points (95% interval)",
        ]
    ]
    for label, record in [
        ("Truss, six searches", study["bounds", "truss"]),
        (
            "[Three-way vote](ALMAGEST.md), same six searches",
            study["hairspring-aphelion", "majority.shell.whole.1"],
        ),
        ("[Saros](GEMINI.md), up to 18 searches", winner),
    ]:
        v = int(record["cross_valid"])
        c = int(record["cross_within_1"])
        g = float(record["cross_group_pct"])
        d, lo, hi = [float(record["cross_delta_" + k]) for k in ("pp", "low", "high")]
        change = (
            "Baseline" if record["method"] == "truss" else change_in_points(d, lo, hi)
        )
        values = [f"{v:,}", f"{c:,}", f"{g:.2f}%", change]
        if record is winner:
            values = [f"**{s}**" for s in values]
        data.append([label, *values])
    return rows(data)


def tables(folder):
    frozen = receipt.fitted(folder)
    receipt.validation(folder, frozen)
    return [
        validated(load(folder / "validation.json")),
        development(folder),
        timing(load(folder / "replay.json")),
    ]


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify the study README")
    args = p.parse_args()
    evidence = tables(receipt.FOLDER)
    if args.check:
        page = (HERE / "README.md").read_text()
        check(all(page.count(t) == 1 for t in evidence), "published Saros tables")
        print("Validation, training and timing tables verified.")
    else:
        print("\n\n".join(evidence))


if __name__ == "__main__":
    run()
