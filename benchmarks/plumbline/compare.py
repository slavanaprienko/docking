"""Paired evaluation of sealed Plumbline results against frozen CPU controls."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json

from benchmarks.box.report import outcomes, registration
from benchmarks.pareto.analysis import intervals
from benchmarks.pareto.study import read
from benchmarks.trim.ledger import load_controls
from . import flexibility

CONTROLS = Path(__file__).parents[1] / "trim" / "evidence" / "controls.csv.gz"


def group_effects(cases, left, right, keys):
    """Compare methods after giving every receptor group the same weight."""
    by_group = defaultdict(list)
    for k in keys:
        case = cases[k]
        by_group[case.family, case.group].append(int(right[k].hit) - int(left[k].hit))
    means = [sum(values) / len(values) for values in by_group.values()]
    return dict(
        groups=len(means),
        group_mean_pp=100.0 * sum(means) / len(means),
        positive_groups=sum(value > 0.0 for value in means),
        negative_groups=sum(value < 0.0 for value in means),
    )


def summary(scores, *, repeats=10000, against=None, subset="all", rotors=False):
    cases = registration()
    baselines = load_controls(read(CONTROLS), cases)
    measured = outcomes(scores, cases)
    if set(measured).intersection(baselines):
        raise ValueError("A measured method shadows a frozen baseline")
    subsets = defaultdict(list)
    counts = flexibility.load() if rotors or subset.startswith("rotors/") else {}
    for k, case in cases.items():
        if counts:
            subsets["rotors/" + flexibility.band(counts[k])].append(k)
        subsets[case.family].append(k)
        subsets["all"].append(k)
        subsets["panel/" + k[0]].append(k)
        subsets["extension" if k[0].endswith("-added") else "original"].append(k)
        if case.family != "PoseBusters":
            subsets["cross-docking"].append(k)
        subsets["source/" + case.site].append(k)
        if case.site in {"independent", "occupied"}:
            subsets["independent"].append(k)
        if all(not controls[k].error for controls in baselines.values()):
            subsets["all_controls_evaluable"].append(k)
    if len(subsets["cross-docking"]) != 2464:
        raise ValueError("Unexpected cross-docking denominator")
    results = {}
    for name, model in {**baselines, **measured}.items():
        results[name] = {
            label: dict(
                n=len(keys),
                hit=sum(model[k].hit for k in keys),
                near=sum(model[k].near for k in keys),
                failed=sum(
                    bool(getattr(model[k], "failed", getattr(model[k], "error", False)))
                    for k in keys
                ),
            )
            for label, keys in subsets.items()
        }
    all_methods = {**baselines, **measured}
    if subset not in subsets:
        raise ValueError("Unknown stratum")
    if against is not None and against not in all_methods:
        raise ValueError("Unknown comparator")
    sample = {k: cases[k] for k in subsets[subset]}
    comparators = [against] if against is not None else list(baselines)
    pairs = [(a, b) for a in comparators for b in measured if a != b]
    if not pairs:
        raise ValueError("At least one distinct pair of methods is required")
    confidence = intervals(
        sample, [(all_methods[a], measured[b]) for a, b in pairs], repeats=repeats
    )
    contrasts = []
    for (a, b), interval in zip(pairs, confidence, strict=True):
        left, right = all_methods[a], measured[b]
        wins = sum(right[k].hit and not left[k].hit for k in sample)
        losses = sum(left[k].hit and not right[k].hit for k in sample)
        strata = {"independent", "cross-docking", *(c.family for c in cases.values())}
        contrasts.append(
            dict(
                control=a,
                method=b,
                wins=wins,
                losses=losses,
                delta_pp=100.0 * (wins - losses) / len(sample),
                ci95_pp=interval,
                **group_effects(cases, left, right, sample),
                by_stratum={
                    label: group_effects(cases, left, right, subsets[label])
                    for label in sorted(strata)
                }
                if subset == "all"
                else {},
            )
        )
    return dict(
        results=results,
        contrasts=contrasts,
        subset=subset,
        n=len(sample),
        receptor_bootstraps=repeats,
        seed=17,
    )


def show(report):
    rows = report["results"]
    labels = (
        "all",
        "cross-docking",
        "Astex",
        "PoseX-CD",
        "Wierbowski",
        "Tide",
        "PoseBusters",
    )
    print(f"{'Method':>24}", *(f"{name:>13}" for name in labels), "near failures")
    for name, row in sorted(rows.items(), key=lambda item: -item[1]["all"]["hit"]):
        print(
            f"{name:>24}",
            *(f"{row[k]['hit']:>8}/{row[k]['n']:<4}" for k in labels),
            row["all"]["near"],
            row["all"]["failed"],
        )
    print(f"Paired differences on {report['subset']} ({report['n']} cases)")
    for p in report["contrasts"]:
        low, high = p["ci95_pp"]
        print(
            f"{p['method']:>24} vs {p['control']:<16} {p['delta_pp']:+.2f} pp "
            f"({low:+.2f}, {high:+.2f})  {p['wins']} wins {p['losses']} losses"
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument("--repeats", type=int, default=10000)
    p.add_argument(
        "--against", help="Compare all measured rows with a specified method"
    )
    p.add_argument("--subset", default="all", help="Subset for the paired differences")
    args = p.parse_args()
    report = summary(
        args.scores, repeats=args.repeats, against=args.against, subset=args.subset
    )
    show(report)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
