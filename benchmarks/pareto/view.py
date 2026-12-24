"""Build an offline copy of the same-host CPU comparison from the published CSV."""
import argparse
import csv
import io
import json
from pathlib import Path

from .compare import NAMES, label
from .study import ROOT, finite, require

CONTROLS = {"GNINA default", "GNINA fast", "AutoDock Vina", "QuickVina 2", "smina"}


def tables(text):
    from .analysis import frontier
    result = {}
    for row in csv.DictReader(io.StringIO(text)):
        name = row["engine"]
        group = result.setdefault(row["subset"], {})
        require(name not in group, f"Duplicate result for {name}")
        n, common, hits, near, errors, best = (
            int(row[key]) for key in ("cases", "common_timed", "valid_top1", "within_2A", "errors", "frontier"))
        require(0 < common <= n and 0 <= hits <= near <= n and 0 <= errors <= n - hits,
                f"Invalid coverage or count for {name}")
        require(row["valid_percent"] == f"{100*hits/n:.4f}", f"Inconsistent accuracy for {name}")
        mean, med, p95 = (finite(row[key], positive=True) for key in ("mean_s", "median_s", "p95_s"))
        require(p95 >= med and best in (0, 1), f"Invalid clock or frontier flag for {name}")
        group[name] = dict(name=name, n=n, timed=common, hits=hits, near=near, errors=errors,
                           mean=mean, median=med, p95=p95, best=best, reference=name in CONTROLS)
    require("All cases" in result, "Missing main table")
    for subset, group in result.items():
        require(set(group) == set(NAMES.values()) | CONTROLS, f"Incomplete table for {subset}")
        require(len({(r["n"], r["timed"]) for r in group.values()}) == 1, "Different denominators")
        expected = frontier({name: (r["mean"], r["hits"]) for name, r in group.items()})
        require(expected == {name for name, r in group.items() if r["best"]},
                f"Incorrect time–accuracy frontier for {subset}")
    return {key: list(rows.values()) for key, rows in result.items()}


def snapshot(text, panel):
    """Show the full comparison from the bundled numbers without a second checkout."""
    from .report import fmt, percent, table

    key = label(panel)
    group = tables(text)[key]
    total, timed = group[0]["n"], group[0]["timed"]
    prefix = "" if panel == "main" else key + " · "
    title = (f"{prefix}Nine requested poses, {total:,} cases, "
             f"{timed:,} common timed calls per method")
    rows = [[f'**{q["name"]}**' if q["best"] else q["name"],
             f'{q["hits"]:,} ({percent(q["hits"], total)})', q["near"], q["errors"],
             *(fmt(q[x]) for x in ("mean", "median", "p95"))] for q in group]
    return title + "\n\n" + table(["CPU engine", "Valid first poses", "Within 2 Å", "Errors",
                                      "Mean s", "Median s", "P95 s"], rows)


def readme_tables(text):
    """Render release highlights from the same numbers as the profile browser."""
    from .presets import PRESETS
    from .report import percent, table
    from .study import FAMILIES

    data = tables(text)
    methods = CONTROLS | {NAMES[code] for code in (*PRESETS, "v015")}
    choices = sorted((r for r in data[label("main")] if r["name"] in methods),
                     key=lambda r: (-r["hits"], r["mean"], r["name"]))
    best = max(r["hits"] for r in choices)
    fastest = min(r["mean"] for r in choices)

    def emphasize(value, highlight):
        return f"**{value}**" if highlight else value

    main = table(["CPU engine", f'Valid top-1 ({choices[0]["n"]:,})', "Within 2 Å", "Errors",
                  "Mean s", "Median s", "P95 s"], [
        [r["name"], emphasize(f'{r["hits"]:,} ({percent(r["hits"], r["n"])})', r["hits"] == best),
         f'{r["near"]:,}', r["errors"], emphasize(f'{r["mean"]:.2f}', r["mean"] == fastest),
         f'{r["median"]:.2f}', f'{r["p95"]:.2f}'] for r in choices])
    labels = ["CPU engine"]
    by_family = {r["name"]: [] for r in choices}
    for family in FAMILIES.values():
        subset = data[family]
        labels.append(f'{family} ({subset[0]["n"]:,})')
        counts = {r["name"]: r["hits"] for r in subset if r["name"] in methods}
        maximum = max(counts.values())
        for name in by_family:
            by_family[name].append(emphasize(f"{counts[name]:,}", counts[name] == maximum))
    return main, table(labels, [[k, *v] for k, v in by_family.items()])


def check_readme(text, readme):
    """Catch changes to either numerical table without rewriting the README."""
    for block in readme_tables(text):
        require(readme.count(block) == 1, "Update the README tables with --table summary")


def check_bundled(study, nine, text, page):
    """Check counts against local receipts and the main table against the CSV."""
    from .analysis import describe
    from .compare import subsets
    grid = tables(text)
    sections = dict(subsets(study, nine))
    require(grid.keys() == sections.keys(), "Missing or unknown subset")
    for subset, keys in sections.items():
        records = {r["name"]: r for r in grid[subset]}
        for code, name in NAMES.items():
            actual = describe(nine.trim[code][k] for k in keys)
            row = records[name]
            require((row["n"], row["near"], row["hits"], row["errors"]) ==
                    (actual["n"], actual["geometric"], actual["hits"], actual["errors"]),
                    f"Changed counts for {subset}/{name}")
            if row["timed"] == row["n"]:
                require(all(row[k] == actual[k] for k in ("mean", "median", "p95")),
                        f"Changed times for {subset}/{name}")
    require(snapshot(text, "main").split("\n\n", 1)[1] in page, "Published comparison table differs")


def flags():
    """Use the production profile names and measurement arguments for copyable flags."""
    from .nine import GRID
    from .presets import PRESETS
    from .run import recipe

    result = {}
    for code, name in NAMES.items():
        if code == "v015":
            continue
        profile, budget, box = recipe(code)
        command = f"--profile {profile} --search-budget {budget} --threads 1 --modes 9 --seed 17"
        result[name] = dict(flags=command + (" --box-only" if box else ""),
                            ordinary=code in GRID, preset=code in PRESETS)
    return result


def render(text):
    rows = tables(text)
    template = (ROOT / "viewer.html.in").read_text(encoding="utf-8")
    require(template.count("/*DATA*/") == template.count("/*OPTIONS*/") == 1, "Missing data slot")
    # Only JSON-encoded data enters the script. Labels are written with textContent.
    def encoded(obj):
        return json.dumps(obj, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("/*OPTIONS*/", encoded(flags())).replace("/*DATA*/", encoded(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path to a new .html file")
    args = parser.parse_args()
    if args.output.suffix != ".html":
        parser.error("Choose a file ending in .html")
    html = render((ROOT / "comparison.csv").read_text(encoding="utf-8"))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(html)
    print(args.output)


if __name__ == "__main__":
    main()
