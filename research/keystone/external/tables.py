"""Render the comparison tables from the verified historical group record."""

from pathlib import Path
from research.tributary.kit import load
from .stats import LABELS, METHODS

ROOT = Path(__file__).resolve().parents[1]
PANELS = {
    "posex": "PoseX-CD human",
    "astex": "Astex Non-native",
    "astex-reverse": "Astex reverse",
    "wierbowski": "Wierbowski",
    "tide": "Tide",
    "posebusters": "PoseBusters v2",
    "redocking": "PoseX-SD",
}


def pct(x):
    return f"{100 * x:.1f}%"


def pp(x):
    digits = 2 if 0 < abs(x) < 0.0005 else 1
    return f"{100 * x:+.{digits}f}".replace("-", "−")


def comparison(row, k, macro=False):
    key = "delta_macro" if macro else "delta"
    lo, hi = row[key + "_interval"][k]
    return f"{pp(row[key][k])} [{pp(lo)}, {pp(hi)}]"


def render_table(columns, rows):
    def line(a):
        if len(a) != len(columns):
            raise ValueError("Wrong number of columns")
        return "| " + " | ".join(map(str, a)) + " |"

    return "\n".join(
        [
            line(columns),
            line(["---"] + ["---:"] * (len(columns) - 1)),
            *[line(v) for v in rows],
        ]
    )


def format_cells(r, kind):
    if kind in ("rate", "macro"):
        largest = max(r["hits" if kind == "rate" else "macro"])
        for k, v in enumerate(r[kind]):
            if kind == "macro":
                # Exact ties need no extra digits. Show small leads explicitly.
                near = any(x != largest and pct(x) == pct(largest) for x in r[kind])
                s = f"{v:.3%}" if near else pct(v)
            else:
                s = f"{r['hits'][k]} ({pct(v)})"
            yield (
                f"**{s}**" if (r["hits"][k] if kind == "rate" else v) == largest else s
            )
    else:
        for x in r["timing_common"]:
            yield f"{x[kind]:.2f}"


def render(data):
    s = data["panels"]
    if (
        list(METHODS) != data["methods"]
        or list(LABELS) != data["labels"]
        or set(s) != set(PANELS)
    ):
        raise ValueError("Different methods or panels")

    def grid(kind):
        field = "Groups" if kind == "macro" else "Cases" if kind == "rate" else "Timed"
        return render_table(
            ["Panel", field, *LABELS],
            [
                [
                    label,
                    s[p]["groups"]
                    if kind == "macro"
                    else f"{s[p]['cases']:,}"
                    if kind == "rate"
                    else f"{s[p]['timing_common'][0]['n']:,}",
                    *format_cells(s[p], kind),
                ]
                for p, label in PANELS.items()
            ],
        )

    def paired(j):
        return render_table(
            [
                "Panel",
                "Truss only",
                LABELS[j] + " only",
                "Case difference, points",
                "Group difference, points",
            ],
            [
                [
                    name,
                    s[p]["gained"][j],
                    s[p]["lost"][j],
                    comparison(s[p], j),
                    comparison(s[p], j, True),
                ]
                for p, name in PANELS.items()
            ],
        )

    def panel(p):
        row = s[p]
        return render_table(
            [
                "CPU method",
                "Within 2 Å",
                "Valid ≤2 Å",
                "Valid ≤1 Å",
                "Failures",
                "Valid ≤2 Å, 95% interval",
                "Mean s",
                "Median s",
            ],
            [
                [
                    name,
                    row["geometry"][j],
                    row["hits"][j],
                    row["within_1"][j],
                    row["failures"][j],
                    " to ".join(pct(v) for v in row["interval"][j]),
                    f"{row['timing_common'][j]['mean']:.2f}",
                    f"{row['timing_common'][j]['median']:.2f}",
                ]
                for j, name in enumerate(LABELS)
            ],
        )

    details = "\n\n".join(
        f"### {label} · {s[p]['cases']:,} cases\n\n{panel(p)}"
        for p, label in PANELS.items()
    )
    return f"""# Truss on seven historical CPU benchmarks

Each engine received the same receptor geometry, starting query conformer and search box for a given case. Truss used no reference ligand. We measured the first submitted pose before any common relaxation. A successful pose has symmetry-aware heavy-atom RMSD ≤2 Å in the receptor frame and passes all 20 physical checks. All failures count as misses.

## Valid first poses

{grid("rate")}

The first five panels test cross-docking. The last two test redocking. Bold marks the highest observed recovery in each row. A lead in the table can be smaller than the uncertainty in the comparison.

Truss led by count on six panels. GNINA default led on Astex reverse by eight poses. The clearest differences are on redocking, where Truss recovered 47 more cases on PoseBusters and 62 more on PoseX-SD. On each cross-docking panel the paired 95% interval for Truss versus GNINA default includes zero. Truss and Jade failed to return poses on the same five redocking cases. Three belonged to PoseBusters and two to PoseX-SD.

## How much did the result change?

Each difference subtracts the named control from Truss. The two counts show cases recovered by exactly one of the two methods. The case difference weights every example equally. The group difference gives each protein group equal weight within its own panel. Brackets show paired 95% bootstrap intervals from 10,000 draws of entire protein groups with seed 17. These intervals describe individual comparisons without a correction for multiple testing.

### Truss versus Jade

{paired(1)}

### Truss versus GNINA default

{paired(2)}

## Average across protein groups

{grid("macro")}

On Astex reverse, giving each group equal weight changes the leader. On Astex Non-native the two highest group means differ by just 0.02 percentage points. Group definitions differ across panels and some panels share sources. Pooling all 2,934 attempts into one accuracy would hide both facts.

## Mean wall seconds per invocation

{grid("mean")}

Only cases with a recorded command time for every method enter this table. The accuracy tables use every registered case. Timing covers the process from startup to exit, including any preparation inside the engine and writing the result. It excludes common input staging, separate input format conversion and scoring by the judge.

Truss ran on an AMD EPYC 9655P and Jade on an EPYC 9754, both with twelve concurrent single-threaded commands. The [archived CPU runs](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/results/TIMING.md) used 32 pinned logical CPUs on 16 EPYC 9575F cores. The command timeout was 300 seconds. Different machines and concurrent loads limit speed comparisons. The [paired timing experiment](../README.md#what-it-costs) compares Jade and Truss on one machine.

## What the box tells the engine

The [corrected protocol](https://github.com/slavanaprienko/docking-benchmarks/blob/headwaters-v1.0.0/docs/protocol.md) defines three sources of site information.

- A different bound ligand defined the box for PoseX-CD, Wierbowski, Tide, Astex reverse and 877 Astex Non-native cases. The box extends 4 Å past each end of that ligand on each axis, with a minimum width of 20 Å.
- For the 235 apo Astex cases, the center of a 24 Å cube comes from matched residues. The native ligand helped identify these residues before alignment.
- For PoseX-SD and PoseBusters, the center of the 24 Å cube comes from the experimental query position. These redocking controls supply more information about where the query binds.

The programs applied their own input preparation. The experimental pose was unavailable to the Truss prediction process. Historical panels were excluded from this fit. Previous generations of the project used these panels, so they are comparisons on familiar benchmarks. None of the 678 later additions enters this comparison because 33 of them contributed to training.

## Detailed results

The geometric column ignores physical checks, while both valid columns require all checks. Failure counts include preparation, execution and evaluation errors. A successfully evaluated pose that fails a physical check counts as a miss, with no execution error.

{details}

[Anonymous group counts and intervals](../evidence/external.json) · [Reproduction instructions](../REPRODUCE.md#check-the-historical-comparison) · [Comparison code](report.py)
"""


if __name__ == "__main__":
    print(render(load(ROOT / "evidence/external.json")), end="")
