"""Regenerate the Trim tables or print a single comparison without chemistry packages."""
import argparse
from pathlib import Path

from .analysis import batch_points, frontier
from .compare import VIEWS, comparison_csv, comparisons, label, league, linux_results, ranking, subsets
from .companion import EXTRA
from .ledger import Study
from .nine_audit import LINUX, Study as Nine, verify_linux, verify_pair
from .report import components, full_table, joint, profiles, table
from .study import COLD, LIBRARY, RESULTS, ROOT, WARM, title


def format_table(study, nine, baselines, clock, panel):
    if clock == "batch":
        pts = batch_points(study)
        best = frontier(pts)
        rows = []
        for method in sorted(LIBRARY, key=lambda k: pts[k][0]):
            name = title(method)
            same = sum(bool(r.pose) and r.pose == study.cold[method][key].pose
                       for key, r in study.batch[method].items())
            rows.append([f"**{name}**" if method in best else name, joint(study.batch[method]),
                         same, f"{pts[method][0]:.3f}"])
        return "240 library commands per configuration, 935 queries\n\n" + table(
            ["Profile", "Valid top-1", "Identical to single", "Mean s/ligand"], rows)
    keys = dict(subsets(study, nine))[label(panel)]
    prefix = "" if panel == "main" else label(panel) + " · "
    if clock == "nine":
        ordered, common, timings, best = league(keys, nine.trim, baselines)
        return (f"{prefix}Nine requested poses, {len(keys):,} cases, {len(common):,} common timed calls per method\n\n"
                + ranking(ordered, timings, best))
    data, codes = (study.cold, COLD) if clock == "one" else (study.warm, WARM)
    subset = {code: {k: data[code][k] for k in keys} for code in codes}
    kind = "Fresh command" if clock == "one" else "Running process"
    return f"{prefix}{kind}, one requested pose, {len(keys):,} cases\n\n" + full_table(subset, codes, codes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baselines", type=Path, help="Pinned independent checkout for comparisons")
    p.add_argument("--check", action="store_true", help="Validate evidence and generated Markdown")
    p.add_argument("--table", choices=("nine", "one", "warm", "batch", "summary"), help="Print one table and exit")
    p.add_argument("--panel", choices=VIEWS, default="main")
    args = p.parse_args()
    if args.panel != "main" and args.table in (None, "batch", "summary"):
        p.error("Use --panel with --table nine, one or warm")
    if (args.panel in EXTRA or args.panel == "all" or args.panel.startswith("all-")) and args.table != "nine":
        p.error("Only the nine-output study includes the extra panels")
    if args.table and args.table != "nine" and args.baselines:
        p.error("The other products used --table nine")
    if args.table and args.check:
        p.error("Use --check and --table separately")

    if args.table == "summary":
        from .view import readme_tables
        print("\n\n".join(readme_tables((ROOT / "comparison.csv").read_text(encoding="utf-8"))))
        return
    if args.table == "nine" and args.baselines is None:
        from .view import snapshot
        print(snapshot((ROOT / "comparison.csv").read_text(encoding="utf-8"), args.panel))
        return

    study = Study(RESULTS)
    nine = Nine()
    verify_pair(study, nine)
    baselines = nine.comparators(args.baselines) if args.baselines else None
    if args.table:
        print(format_table(study, nine, baselines, args.table, args.panel))
        return
    linux = Nine(LINUX, packaged=True)
    verify_linux(nine, linux)
    from .nine import CHECK_SETTINGS
    from .replay import report as replay
    from .symmetry import read_distances
    alternate = read_distances(nine.symmetry, nine.trim, study.cases, CHECK_SETTINGS)
    docs = {"PROFILES.md": profiles(study), "COMPONENTS.md": components(study),
            "LINUX.md": linux_results(study, nine, linux), "REPLAY.md": replay(study, nine, alternate)}
    if baselines:
        docs["COMPARISON.md"] = comparisons(study, nine, baselines, alternate)
        docs["comparison.csv"] = comparison_csv(study, nine, baselines)
    if args.check or baselines:
        from .figure import render
        text = docs["comparison.csv"] if baselines else (ROOT / "comparison.csv").read_text(encoding="utf-8")
        docs["frontier.svg"] = render(text)
    for name, content in docs.items():
        path = ROOT / name
        if args.check:
            if not path.is_file() or path.read_text() != content:
                p.exit(1, f"Generated table differs from evidence in {name}\n")
            print("Verified", name)
        else:
            path.write_text(content)
            print("Updated", name)
    if args.check:
        from .view import check_readme
        check_readme((ROOT / "comparison.csv").read_text(encoding="utf-8"),
                     (ROOT.parents[1] / "README.md").read_text(encoding="utf-8"))
        print("Verified both CPU tables in README.md")
    if not baselines:
        if args.check:
            from .view import check_bundled
            check_bundled(study, nine, (ROOT / "comparison.csv").read_text(encoding="utf-8"),
                          (ROOT / "COMPARISON.md").read_text(encoding="utf-8"))
            print("Verified local counts and summary table")
        print("Use --baselines to verify all timings and competitor records.")


if __name__ == "__main__":
    main()
