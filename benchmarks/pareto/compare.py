"""Read the separate independent comparison by case and CPU assignment."""
from .analysis import describe, difference, flexibility, frontier, frontier_frequency, macro, partitions, ready
from .nine import ALL, CHECK_SETTINGS, METHODS
from .report import effect_table, family_table, fmt, joint, page, route_table, table
from .study import FAMILIES, title

NAMES = {code: title(code) if code == "v015" else "Trim " + title(code) for code in METHODS}


def measures(rows, keys):
    return {k: rows[k] for k in keys}


def league(cases, original, extra=None):
    """All registered cases count toward accuracy. Clocks use a common intersection."""
    values = {NAMES[k]: measures(v, cases) for k, v in original.items()}
    if extra is not None:
        values.update({label: measures(records, cases) for label, records in extra.items()})
    common = [k for k in cases if all(panel[k].seconds is not None for panel in values.values())]
    metrics = {name: describe(ready(result, common)) for name, result in values.items()}
    points = {label: (metrics[label]["mean"], sum(r.hit for r in outcome.values()))
              for label, outcome in values.items()}
    best = frontier(points)
    names = sorted(points, key=lambda label: (-points[label][1], points[label][0], label))
    return {name: values[name] for name in names}, common, metrics, best


def group_table(cases, values):
    subsets = dict(partitions(cases))
    return table(["CPU engine", "Original 2,094", "Added 678", "Cross-docks 2,464",
                  "Mean across groups", "All 2,772"],
                 [[name, *(joint(rows, subsets[group]) for group in ("Original", "Added", "Cross-docking")),
                   f"{100*macro(cases, rows):.1f}%", joint(rows)] for name, rows in values.items()])


def ranking(values, metrics, best):
    lines = []
    for name, rows in values.items():
        d = metrics[name]
        all_cases = describe(rows.values())
        lines.append([f"**{name}**" if name in best else name, joint(rows), all_cases["geometric"],
                      all_cases["errors"], fmt(d["mean"]), fmt(d["median"]), fmt(d["p95"])])
    return table(["CPU engine", "Valid first poses", "Within 2 Å", "Errors", "Mean s", "Median s",
                  "P95 s"], lines)


def completed_calls(values, common):
    """Use one fixed subset without command or evaluation errors in any configuration."""
    from statistics import median

    shared = [k for k in common if all(rows[k].pose and not rows[k].error for rows in values.values())]
    if not shared:
        return "No case had a recorded prediction without errors for every configuration."
    from .presets import PRESETS
    presets = {NAMES[c] for c in (*PRESETS, "v015")}
    cells = []
    for name, rows in values.items():
        if name in NAMES.values() and name not in presets:
            continue
        times = describe(ready(rows, shared))
        ratios = [median(values[ref][k].seconds / rows[k].seconds for k in shared)
                  for ref in ("GNINA default", "AutoDock Vina")]
        cells.append([name, fmt(times["mean"]), fmt(times["median"]), fmt(times["p95"]),
                      *(f"{v:.2f}×" for v in ratios)])
    return (f"All {len(values)} configurations returned predictions without command or evaluation errors on "
            f"the same {len(shared):,} cases. This timing check drops timeouts and other errors. "
            "Incorrect poses still count. The two right columns show the median of per-case time ratios. "
            "A value above 1 means the row took less time than the named reference.\n\n" +
            table(["CPU engine", "Mean s", "Median s", "P95 s", "GNINA default / row", "Vina / row"], cells))


def frontier_table(cases, results, common, leading, repeats):
    frequency = frontier_frequency(cases, results, common, repeats=repeats)
    return table(["Configuration", "Observed frontier", "On frontier in resamples"], [
        [name, "Yes" if name in leading else "No", f"{100*frequency[name]:.1f}%"]
        for name in results])


PRIMARY = {
    "main": "All cases",
    "cross": "Cross-docking",
    "occupied": "Occupied cross-docks",
    "apo": "Astex apo",
    "original": "Original",
    "added": "Added",
    "posex-added-human": "PoseX-CD human, added",
    "posex-added-nonhuman": "PoseX-CD nonhuman, added",
    **{name + "-combined": FAMILIES[name] for name in ("posex", "wierbowski", "tide")},
}

COUNTS = {
    "flexible": "Marker, at least four rotatable bonds",
    "less-flexible": "Marker, zero to three rotatable bonds",
    "unique": "Main, one per current input",
    "all": "All ten panels",
    "all-unique": "All panels, one per current input",
    "all-cross": "Cross-docking with reverse Astex",
    "all-redocking": "Redocking with PoseX-SD",
}


VIEWS = {**PRIMARY, **COUNTS, **{panel: "Panel " + panel for panel in ALL}}


def label(panel):
    return VIEWS[panel]


def grouped(study, nine):
    all_cases = [k for k in nine.cases if k[0] != "astex-sites"]
    redocks = {"posebusters", "redocking"}
    return {
        **flexibility(study),
        "unique": [k for k in study.cases if k in nine.retained],
        "all": all_cases,
        "all-unique": [k for k in all_cases if k in nine.retained],
        "all-cross": [k for k in all_cases if k[0] not in redocks],
        "all-redocking": [k for k in all_cases if k[0] in redocks],
    }


def subsets(study, nine):
    from .companion import EXTRA
    from .stage import PANELS
    yield from partitions(study.cases)
    for p in (*PANELS, *EXTRA):
        yield label(p), [k for k in nine.cases if k[0] == p]
    for key, cases in grouped(study, nine).items():
        yield label(key), cases


def comparison_csv(study, nine, externals):
    """Expose the common clock and full accuracy denominator for each reported subset."""
    from csv import writer
    from io import StringIO

    buffer = StringIO()
    output = writer(buffer, lineterminator="\n")
    output.writerow(["subset", "engine", "cases", "valid_top1", "valid_percent", "within_2A",
                     "errors", "common_timed", "mean_s", "median_s", "p95_s", "frontier"])
    for subset, keys in subsets(study, nine):
        records, common, clocks, frontier = league(keys, nine.trim, externals)
        for engine, values in records.items():
            m = describe(values.values())
            clock = clocks[engine]
            output.writerow([subset, engine, m["n"], m["hits"], f'{100*m["hits"]/m["n"]:.4f}',
                             m["geometric"], m["errors"], len(common),
                             *(repr(clock[k]) for k in ("mean", "median", "p95")),
                             int(engine in frontier)])
    return buffer.getvalue()


def linux_results(study, tuned, linux, repeats=10000):
    """Treat the second build as a portability check, outside profile selection."""
    from statistics import median

    from .report import percent
    main = list(study.cases)
    rows = []
    shifts = []
    changes = []
    for code in CHECK_SETTINGS:
        a, b = tuned.trim[code], linux.trim[code]
        base, packaged = (describe(s[k] for k in main) for s in (a, b))
        identical = sum(bool(a[k].pose) and a[k].pose == b[k].pose for k in main)
        rows.append([title(code), joint(a, main), joint(b, main), packaged["errors"], f"{identical:,}",
                     fmt(base["mean"]), fmt(packaged["mean"]), fmt(packaged["p95"])])
        changes.append((title(code), a, b))
        distances = [linux.agreement[code][k][1] for k in main if a[k].pose and b[k].pose]
        counts = [sum(d <= limit for d in distances) for limit in (.5, 1., 2.)]
        shifts.append([title(code), len(distances), f"{median(distances):.3f}",
                       *(f"{n:,} ({percent(n, len(distances))})" for n in counts)])
    extras = []
    for k in CHECK_SETTINGS:
        rows_for_code = []
        for panel in ("astex-reverse", "redocking", "astex-sites"):
            cases = [key for key in tuned.cases if key[0] == panel]
            rows_for_code.extend(joint(s.trim[k], cases) for s in (tuned, linux))
        extras.append([title(k), *rows_for_code])
    return page("Linux download and source builds", [
        "We tested four settings twice on the same EPYC 9575F host. The Scout test used an explicit "
        "1/16 budget. The release defaults to 1/8 for Scout. Sprint, Cruise and Deep used their "
        "release defaults. The main run used a "
        "Release build tuned for the host CPU. The second used the exact x86-64 executables and library "
        "from the [Linux release](https://github.com/slavanaprienko/docking/releases/tag/v0.16.0). "
        "The two runs used the same Python environment, model files, input structures, search settings, "
        "verifier and logical CPU for each case. The second run began after the first finished.",
        "## First poses on 2,772 cases",
        "A hit requires RMSD ≤2 Å and all 20 physical checks on the first pose. Errors count as misses. "
        "Identical counts exact matches of the serialized first molecular block, excluding the title and "
        "score fields. Small numerical differences can change this count without changing the hit rate.",
        table(["Profile", "Tuned hits", "Download hits", "Download errors", "Identical",
               "Tuned mean s", "Download mean s", "Download P95 s"], rows),
        "Each mean includes all 2,772 commands, with one pinned thread per command and up to nine outputs. "
        "The [multi-engine comparison](COMPARISON.md) restricts timing to cases where every product "
        "launched. A different compiler, CPU or load can change runtime and poses. These rows measure "
        "the two builds as delivered, including any variation between repeated calls.",
        "## How closely do the two builds agree?",
        "We compared the two first poses directly in the receptor frame. The distance is the "
        "symmetry-aware heavy-atom RMSD between the predictions, with no alignment of one ligand "
        "onto the other. This measures reproducibility. Two predictions can agree and both miss the "
        "experimental pose.",
        table(["Profile", "Pairs", "Median Å", "Within 0.5 Å", "Within 1 Å", "Within 2 Å"], shifts),
        "Use the same binaries, input structures and seed when comparing individual poses. "
        "The [measurement records](linux/outcomes.csv.gz) give the distance for each pair in "
        "`between_builds_angstrom` and identify the matching source-build pose in `tuned_pose`.",
        "## Paired change from tuned to download",
        effect_table(study.cases, changes, repeats),
        "The intervals resample receptor groups as in [the component study](COMPONENTS.md#uncertainty). "
        "The profile selector uses the main run only.",
        "## Linux download by benchmark",
        family_table(study.cases, {k: measures(linux.trim[k], main) for k in CHECK_SETTINGS},
                     {k: title(k) for k in CHECK_SETTINGS}),
        "## Companion studies and alternate sites",
        table(["Profile", "Reverse Astex tuned", "Download (488)", "PoseX-SD tuned", "Download (352)",
               "Alternate sites tuned", "Download (16)"], extras),
        "The last pair repeats 16 primary cases under a different Astex marker. "
        "See [per-case numerical records](linux/) and [verification instructions](README.md).",
    ])


def symmetry_table(primary, alternate):
    """Keep the primary physical checks and the original denominator under both rules."""
    from .report import percent

    rows = []
    for name, records in primary.items():
        if name not in alternate:
            continue
        regular = sum(outcome.hit for outcome in records.values())
        paired = changed = gained = lost = 0
        for key, outcome in records.items():
            distance = alternate[name][key]
            if distance is None:
                if outcome.rmsd is not None:
                    raise ValueError(f"Missing paired aromatic RMSD for {name}/{key}")
                continue
            if outcome.rmsd is None:
                raise ValueError(f"Unexpected aromatic RMSD for {name}/{key}")
            paired += 1
            near = distance <= 2.
            hit = near and outcome.checks == "1" * 20
            changed += near != outcome.near
            gained += hit and not outcome.hit
            lost += outcome.hit and not hit
        after = regular + gained - lost
        rows.append([name, paired, changed, joint(records),
                     f"{after:,} ({percent(after, len(records))})", gained, lost])
    return table(["CPU configuration", "Paired", "2 Å flips", "Primary hits", "Aromatic hits",
                  "Gained", "Lost"], rows)


def comparisons(study, nine, externals, alternate, repeats=10000):
    cases = study.cases
    main, common, stats, leading = league(cases, nine.trim, externals)
    comp = {}
    for panel in ("astex-reverse", "redocking", "astex-sites"):
        keys = [k for k in nine.cases if k[0] == panel]
        comp[panel] = league(keys, nine.trim, externals)
    methods = {name: name for name in main}
    pairing = []
    for code in sorted(study.cold, key=lambda c: stats[NAMES[c]]["mean"]):
        single = study.cold[code]
        many = main[NAMES[code]]
        same = sum(bool(single[k].pose) and single[k].pose == many[k].pose for k in cases)
        a, b, g, lost = difference(single, many, cases)
        pairing.append([title(code), same, a, b, g, lost])
    x = {code: main[NAMES[code]] for code in ("s32", "q16", "q8", "q4", "n16", "n4", "n1", "w1", "v015")}
    same = sum(bool(x["v015"][k].pose) and x["v015"][k].pose == x["w1"][k].pose for k in cases)
    speedup = 1 - stats[NAMES["w1"]]["mean"] / stats[NAMES["v015"]]["mean"]
    marked = {k: v for k, v in cases.items() if v.occupied}
    guidance = [(title(c[:-4]), main[NAMES[c]], main[NAMES[c[:-4]]]) for c in METHODS if c.endswith("-box")]
    comparisons = [
        ("Vina → Sprint 1/32", main["AutoDock Vina"], x["s32"]),
        ("GNINA fast → Scout 1/16", main["GNINA fast"], x["q16"]),
        ("Scout 1/16 → Scout 1/8", x["q16"], x["q8"]),
        ("GNINA default → Scout 1/8", main["GNINA default"], x["q8"]),
        ("Sprint 1/32 → Sprint 1/4", x["s32"], main[NAMES["s4"]]),
        ("GNINA default → Cruise 1/16", main["GNINA default"], x["n16"]),
        ("GNINA default → Cruise 1/4", main["GNINA default"], x["n4"]),
        ("GNINA default → Deep full", main["GNINA default"], x["w1"]),
        ("GNINA default → Deep full box only", main["GNINA default"], main[NAMES["w1-box"]]),
        ("Deep 1/2 → Deep full", main[NAMES["w2"]], x["w1"]),
        ("Trim 0.15 → Deep full", x["v015"], x["w1"]),
        ("Scout 1/4 → Cruise 1/4", x["q4"], x["n4"]),
        ("Cruise 1/16 → Cruise 1/4", x["n16"], x["n4"]),
        ("Cruise 1/4 → Deep full", x["n4"], x["w1"]),
        ("Cruise full → Deep full", x["n1"], x["w1"]),
    ]
    sections = [
        "These CPU commands ran on one AMD EPYC 9575F host. All programs for a given case used "
        "the same pinned logical CPU, one thread, seed 17 and a request for up to nine poses. "
        "One launcher enforces a 300-second command limit and records elapsed time for every program. "
        "The comparator jobs and Trim jobs ran in separate time windows. The worker had 32 logical "
        "CPUs on 16 physical cores. Both Trim versions used source builds tuned for this CPU. "
        "See the [Linux download comparison](LINUX.md) for the portable binaries.",
        "Each workflow starts from the same receptor, query and pocket source. For marked sites every "
        "workflow gets the box defined by the bound molecule. Trim can use its atoms as well. A Trim row "
        "labeled box retains the bounds and drops that guidance. The query’s crystal structure stays "
        "with the evaluator. In the apo controls it identifies pocket residues during preparation. "
        "In redocking it supplies the box center. [Input rules and exact commands](README.md).",
        "## Accuracy and time",
        "[Download the table as CSV](comparison.csv) for every configuration, dataset and panel. "
        "The file includes the accuracy denominator and number of common timed calls in every row.",
        "One success requires symmetry-aware RMSD ≤2 Å and all 20 PoseBusters checks on the first pose "
        "before any separate relaxation. Every error counts as a miss. The 2,772 cases comprise 2,464 "
        "cross-docks and 308 redocks.",
        f"The timing columns use the same {len(common):,} cases with a launched call for every method. "
        "Elapsed seconds include process startup, the program’s own preparation, search, ranking and writing "
        "the results. Input conversion outside the command and verification are separate. Bold names are on "
        "the observed frontier for mean time and valid hits across this entire table.",
        ranking(main, stats, leading),
        f"Deep and Trim 0.15 produced the same first pose in {same:,} of {len(cases):,} cases. "
        "We compared the full first molecular block, excluding the title and score fields. "
        f"Deep used {speedup:.1%} less time on average across the {len(common):,} common timed calls.",
        "## Valid first poses by benchmark",
        family_table(cases, main, methods),
        "## Original and added cases",
        group_table(cases, main),
        "## Paired comparisons",
        "Each direction runs from the first named configuration to the second. The intervals resample "
        "registered groups within each family. See [uncertainty](COMPONENTS.md#uncertainty) for details.",
        effect_table(cases, comparisons, repeats),
        "## Pocket marker",
        f"The {len(marked):,} occupied cross-docks have a molecule that marks the pocket. In the "
        "first run its coordinates set the box. In the second the same coordinates and element "
        "types can also guide search and ranking. Each pair uses the same box, profile, budget and "
        "starting query. The Scout control used the explicit 1/16 budget.",
        effect_table(marked, guidance, repeats),
        "## Does aromatic bond assignment change the comparison?",
        "Equivalent atoms in aromatic rings can receive different single and double bond assignments "
        "in a structure file. We rescored the same first poses after recognizing aromatic rings. "
        "Coordinates, protein alignment, reference selection and all 20 physical checks stay fixed. "
        "We used the four settings from the Linux build check and all five external runs. "
        "Paired counts poses with two RMSD measurements. A flip crosses the 2 Å cutoff, even if a "
        "physical check still fails. Both recovery columns use all 2,772 cases.",
        symmetry_table(main, {**nine.alternatives, **{NAMES[k]: v for k, v in alternate.items()}}),
        "The main comparison and profile selector use the original RMSD throughout. "
        "[Distances for both rules](nine/symmetry.csv.gz) · [Second-platform replay](REPLAY.md) · "
        "[Reproduce this check](README.md#verify-the-first-poses).",
        "## When the site molecule guides conformer generation",
        "Cruise and Deep here use equal native search budgets. Only the first group qualifies for Weft. "
        "The grouping uses the starting query and keeps every case, including any conformer fallback. "
        "The table counts hits that Deep gained or lost relative to Cruise. Mean times cover every Trim command.",
        route_table(study, nine.trim),
        "## Speed on completed cases",
        completed_calls(main, common),
        "## How stable is the speed–accuracy frontier?",
        f"We resampled whole receptor groups {repeats:,} times within datasets and recomputed both "
        "accuracy and mean time for each sample. Every configuration saw the same draws. We kept "
        "each dataset’s original weight for accuracy and its share of the common calls for timing. "
        "This measures sensitivity to case mix. Repeating the run on a different CPU may change the timings.",
        frontier_table(cases, main, common, leading, repeats),
        "## Additional tests",
        "The 488 reversed Astex cross-docks change which ligand is being predicted. The 352 PoseX-SD "
        "cases are redocks. Neither changes the denominator above. The final column repeats 16 existing "
        "Astex cases using the pocket marker with the most heavy atoms.",
    ]
    lines = []
    keys = [k for k in nine.cases if k[0] == "astex-sites"]
    original = [("astex", k[1]) for k in keys]
    for name in main:
        values = [name]
        for panel in ("astex-reverse", "redocking"):
            rows, shared, metrics, best = comp[panel]
            values.extend((joint(rows[name]), fmt(metrics[name]["mean"])))
        values.extend((joint(main[name], original), joint(comp["astex-sites"][0][name])))
        lines.append(values)
    sections.extend([
        table(["Engine", "Reverse Astex (488)", "Mean s", "PoseX-SD (352)", "Mean s",
               "Original marker (16)", "Largest marker (16)"], lines),
        f"Timing uses the common {len(comp['astex-reverse'][1])} reverse cross-docks and "
        f"{len(comp['redocking'][1])} redocks with launches for every method. The 16 alternate sites "
        "were registered by the benchmark project before the comparison.",
        "The CSV also gives descriptive totals for all 3,612 cases, including 2,952 cross-docks and "
        "660 redocks. The alternative markers never count twice. The independent benchmark’s secondary "
        "count sets aside eight cases with retired entries and five repeated inputs. It leaves 2,759 "
        "main cases and 3,599 across all panels. The primary counts retain all cases.",
        "## One output and nine outputs",
        "These are paired observations from two machines. The single-output commands ran on an EPYC 7713 "
        "and the nine-output commands ran on the EPYC 9575F. A difference could come from either the "
        "machine or the requested list length. Identical counts compare serialized first-pose molecular blocks.",
        table(["Configuration", "Identical", "Top-1 with one output", "Top-1 with nine outputs", "Gained", "Lost"], pairing),
    ])
    return page("Same-host CPU comparison", sections)
