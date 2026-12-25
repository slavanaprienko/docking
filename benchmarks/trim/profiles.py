"""Show the latest CPU measurements without installing the docking dependencies."""

import argparse
import math

from .config import BOX, REFERENCE, PANELS_BY_NAME, PRESETS, flags, fraction, is_trim, mode, name
from .results import CSV, accuracy_order, frontier_keys, speed_order, tables


def select(data, *, policy=None, all_engines=False, frontier=False, limit=None):
    if limit is not None and (not math.isfinite(limit) or limit <= 0):
        raise ValueError("Use a finite, positive time limit in seconds")
    # The reference policy falls back to the identical box command when
    # no reference is available. Display that command only once in such panels.
    available = max(r.guided for r in data.values())
    if policy == REFERENCE and not available:
        raise ValueError("This panel has no reference ligands. Use --box-only.")
    policies = [policy] if policy else ([BOX, REFERENCE] if available else [BOX])
    options = [r for r in data.values() if is_trim(r.key) and mode(r.key) in policies]
    if all_engines:
        options.extend(r for k, r in data.items() if not is_trim(k))
        return sorted(options, key=accuracy_order)
    if limit is not None:
        picks = []
        for p in policies:
            usable = [r for r in options if mode(r.key) == p and r.mean <= limit]
            if usable:
                picks.append(min(usable, key=accuracy_order))
        if not picks:
            minimum = min(r.mean for r in options)
            raise ValueError(f"No settings qualify. The shortest measured mean is {minimum:.6f} s.")
        return picks
    keep = frontier_keys(data) if frontier else PRESETS
    return sorted((r for r in options if r.key in keep), key=lambda r: (mode(r.key), speed_order(r)))


def formatted(rows):
    items = [("CPU engine", "Pocket input", "Budget", "Valid top-1", "Mean s", "P95 s")]
    for r in rows:
        reference = mode(r.key) == REFERENCE
        items.append(
            (
                name(r.key),
                "Reference*" if reference else "Box only",
                fraction(r.key) if is_trim(r.key) else "n/a",
                r.recovery,
                f"{r.mean:.3f}",
                f"{r.p95:.2f}",
            )
        )
    widths = [max(len(x) for x in col) for col in zip(*items, strict=True)]
    return "\n".join(
        "  ".join(
            x.ljust(w) if i <= 1 else x.rjust(w) for i, (x, w) in enumerate(zip(row, widths, strict=True))
        )
        for row in items
    )


def summary(data, panel, **kwargs):
    rows = select(data, **kwargs)
    sample = rows[0]
    parts = [
        f"{PANELS_BY_NAME[panel]} · {sample.n:,} cases · {sample.timed:,} timed calls per setting",
        formatted(rows),
    ]
    notes = []
    if any(mode(r.key) == REFERENCE for r in rows):
        n = max(r.guided for r in rows)
        note = f"* Trim uses a reference ligand in {n:,} cases"
        if n != sample.n:
            note += f" and the box alone in the other {sample.n - n:,}"
        notes.append(note + ".")
    notes.append(
        "One CPU thread per command, up to nine poses. A hit requires first-pose RMSD ≤2 Å "
        "and all 20 physical checks. Failures count as misses."
    )
    if kwargs.get("frontier"):
        notes.append("The speed–accuracy frontier is calculated separately for each Trim input policy.")
    if kwargs.get("limit") is not None:
        for r in rows:
            notes.append(f"{mode(r.key)}  {flags(r.key)}")
        notes.append("Use --center and --size for a box or --site reference.sdf for a reference ligand.")
        notes.append("The limit applies to the measured mean. Individual commands can take longer.")
    if sample.n < 100:
        notes.append("Fewer than 100 cases. A few results can change the order.")
    return "\n\n".join(parts + ["\n".join(notes)])


def main(argv=None):
    p = argparse.ArgumentParser(prog="docking profiles", description=__doc__)
    p.add_argument(
        "--panel",
        choices=PANELS_BY_NAME,
        default="main",
        metavar="NAME",
        help="Select the same cases for recovery and timing. Choose from " + ", ".join(PANELS_BY_NAME),
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--box-only",
        action="store_const",
        const=BOX,
        dest="policy",
        help="Show Trim using only the box to define the pocket",
    )
    g.add_argument(
        "--reference-guided",
        action="store_const",
        const=REFERENCE,
        dest="policy",
        help="Use the co-crystallized reference ligand when available",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--frontier", action="store_true", help="Show the observed frontier for each mode")
    g.add_argument(
        "--all",
        action="store_true",
        dest="all_engines",
        help="Include all measured budgets and the five CPU comparison settings",
    )
    g.add_argument(
        "--max-mean",
        type=float,
        dest="limit",
        metavar="SECONDS",
        help="Find the most accurate Trim setting in each mode within this mean run time",
    )
    args = vars(p.parse_args(argv))
    panel = args.pop("panel")
    try:
        print(summary(tables(CSV.read_text(encoding="utf-8"))[panel], panel, **args))
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    return 0
