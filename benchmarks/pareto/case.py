"""Inspect rank one for every CPU configuration on one published benchmark case."""
import argparse
from pathlib import Path

from .compare import NAMES
from .nine_audit import Study
from .report import fmt, table
from .study import require


def row(name, result, flags):
    """Show the unrounded RMSD when rounding could obscure the cutoff."""
    clock = fmt(result.seconds) if result.seconds is not None else "no launch"
    distance = "unavailable"
    if result.rmsd is not None:
        distance = fmt(result.rmsd)
        if float(distance) == 2 and result.rmsd != 2:
            distance = repr(result.rmsd)
    if result.error:
        reason = result.error.replace("_", " ")
    else:
        failed = [k for k, mark in zip(flags, result.checks, strict=True) if mark == "0"]
        missing = result.checks.count("-")
        reasons = [] if result.near else ["no RMSD" if result.rmsd is None else "above 2 Å"]
        reasons.extend(failed)
        if missing:
            reasons.append("1 check missing" if missing == 1 else f"{missing} checks missing")
        reason = ", ".join(reasons) or "pass"
    return [name, clock, distance, f'{result.checks.count("1")}/20', "yes" if result.hit else "no", reason]


def show(study, case, alternate=False, baselines=None):
    matches = [key for key in study.cases if key[1] == case and (key[0] == "astex-sites") == alternate]
    require(len(matches) == 1, f"Expected one match for {case}. See nine/cases.csv for case IDs and markers.")
    key = matches[0]
    site, group = study.cases[key]
    data = {NAMES[k]: v[key] for k, v in study.trim.items()}
    if baselines is not None:
        data.update({k: v[key] for k, v in study.comparators(baselines).items()})
    names = sorted(data, key=lambda k: (data[k].seconds is None, data[k].seconds, k))
    summary = f"{case} · {key[0]} · {site} · group {group} · logical CPU {study.lanes[key]}"
    if alternate:
        summary += "\nThis alternative Astex marker is outside the pooled counts."
    elif key not in study.retained:
        summary += "\nIncluded in the full results and omitted from the one-input sensitivity analysis."
    rows = [row(k, data[k], study.meta["flags"]) for k in names]
    return summary + "\n\n" + table(["CPU configuration", "Seconds", "RMSD (Å)", "Checks passed",
                                      "Valid top-1", "Decision"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="Case ID from benchmarks/pareto/nine/cases.csv")
    parser.add_argument("--alternate-site", action="store_true", help="Use the alternative Astex marker")
    parser.add_argument("--baselines", type=Path, help="Join the five independent comparison runs")
    args = parser.parse_args()
    try:
        print(show(Study(), args.case, args.alternate_site, args.baselines))
    except (OSError, ValueError, ImportError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
