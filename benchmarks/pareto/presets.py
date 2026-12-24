"""Read measured profile tradeoffs without importing chemistry or inference packages."""
import argparse
import math

from .analysis import frontier
from .compare import NAMES, VIEWS, label
from .nine import GRID
from .report import fmt, percent, table
from .run import recipe
from .study import ROOT
from .view import snapshot, tables

PRESETS = ("s32", "q16", "n4", "w1")


def rows_for(grid, *, presets=False, best=False, limit=None):
    """Use only ordinary 0.16 profiles for the budget and frontier choices."""
    choices = {code: grid[NAMES[code]] for code in GRID}
    if presets:
        return list(PRESETS)
    if limit is not None:
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("Pass a finite, positive mean time in seconds")
        candidates = [c for c, r in choices.items() if r["mean"] <= limit]
        if not candidates:
            shortest = min(row["mean"] for row in choices.values())
            raise ValueError(f"No profile qualifies. The smallest observed mean is {shortest:.6f} s")
        return [min(candidates, key=lambda c: (-choices[c]["hits"], choices[c]["mean"], c))]
    codes = frontier({c: (v["mean"], v["hits"]) for c, v in choices.items()}) if best else choices
    return sorted(codes, key=lambda c: (choices[c]["mean"], -choices[c]["hits"], c))


def summary(text, *, best=False, limit=None, panel="main"):
    """Use one published subset for every configuration in the comparison."""
    grid = {r["name"]: r for r in tables(text)[label(panel)]}
    codes = rows_for(grid, presets=not best and limit is None, best=best, limit=limit)
    first = grid[NAMES[codes[0]]]
    heading = "Trim presets"
    if best:
        heading = "Observed frontier across 24 Trim settings"
    elif limit is not None:
        heading = f"Most valid first poses with a measured mean at or below {limit:g} seconds"
    rows = []
    for code in codes:
        row = grid[NAMES[code]]
        profile, budget, _ = recipe(code)
        rows.append([profile, budget, f'{row["hits"]:,}', percent(row["hits"], row["n"]),
                     fmt(row["mean"]), fmt(row["p95"])])
    if panel != "main":
        heading += " · " + label(panel)
    lines = [heading,
             f'{first["n"]:,} cases, {first["timed"]:,} common timed calls per method. '
             "Host-tuned builds. One EPYC 9575F thread per case. Nine poses requested.",
             table(["--profile", "--search-budget", "Hits", "Valid top-1", "Mean s", "P95 s"], rows),
             "A hit requires RMSD ≤2 Å and all 20 physical checks on the first pose. Failures count as misses."]
    if limit is not None:
        lines.append(f"Use --profile {profile} --search-budget {budget} --threads 1 --modes 9")
        lines.append("The limit filters published averages. Individual calls can take longer.")
    elif not best:
        lines.append("Deep is the default. Use --frontier for speed and accuracy tradeoffs or --all to include other engines.")
    if first["n"] < 100:
        lines.append("Fewer than 100 cases. A few predictions can change the ordering.")
    return "\n\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="docking profiles",
                                description="Compare CPU profiles using published measurements.")
    p.add_argument("--panel", choices=VIEWS, default="main", metavar="NAME",
                   help="Use a subset for both recovery and timing. Options include " + ", ".join(VIEWS))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Include all 35 configurations and comparison engines")
    group.add_argument("--frontier", action="store_true",
                       help="Show the observed frontier of the 24 ordinary Trim settings")
    group.add_argument("--max-mean", type=float, metavar="SECONDS",
                       help="Print the most accurate Trim setting within this observed mean time")
    args = p.parse_args(argv)
    try:
        text = (ROOT / "comparison.csv").read_text(encoding="utf-8")
        answer = (snapshot(text, args.panel) if args.all
                  else summary(text, best=args.frontier, limit=args.max_mean, panel=args.panel))
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))
    print(answer)
    return 0
