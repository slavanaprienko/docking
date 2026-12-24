"""Replay the geometry calculation on the same saved poses on a second platform."""
from collections import defaultdict
from dataclasses import dataclass

from .nine import METHODS
from .report import page, table
from .stage import PANELS
from .study import ROOT, digest, finite, read, require, title
from .symmetry import COLUMNS


@dataclass
class Counts:
    total: int = 0
    max_delta: float = 0.
    changed: int = 0
    original: int = 0
    repeated: int = 0
    aromatic: int = 0
    paired: int = 0
    changed_alt: int = 0

    def add(self, record, geometry, aromatic, alternate):
        self.total += 1
        self.max_delta = max(self.max_delta, abs(record.rmsd - geometry))
        self.changed += record.near != (geometry <= 2.0)
        self.original += record.hit
        passes = record.checks == "1" * 20
        self.repeated += passes and geometry <= 2.0
        self.aromatic += passes and aromatic <= 2.0
        if alternate is not None:
            self.paired += 1
            self.changed_alt += (alternate <= 2.0) != (aromatic <= 2.0)


def compare(rows, trim, cases, alternate):
    """Count disagreements explicitly. A small coordinate change can cross the cutoff."""
    panels, methods = defaultdict(Counts), defaultdict(Counts)
    seen = set()
    for row in rows:
        require(tuple(row) == COLUMNS, "Unexpected replay layout")
        key = row["panel"], row["case"]
        code = row["method"]
        require(key in cases and code in trim and (key, code) not in seen, "Unexpected or repeated pair")
        seen.add((key, code))
        rec = trim[code][key]
        require(rec.pose and row["pose"] == rec.pose and rec.rmsd is not None,
                f"First pose mismatch at {key}/{code}")
        normal = finite(row["rmsd_angstrom"])
        aromatic = finite(row["aromatic_rmsd_angstrom"])
        second = alternate[code][key] if code in alternate else None
        for counts in (panels[key[0]], methods[code]):
            counts.add(rec, normal, aromatic, second)
    require(len(seen) == len(cases) * len(trim), "Missing replay measurements")
    return panels, methods


def report(study, nine, alternate):
    source = ROOT / "replay.csv.gz"
    checksum = digest(source)
    panels, methods = compare(read(source), nine.trim, study.cases, alternate)
    total = sum(x.total for x in panels.values())
    flips = sum(x.changed for x in panels.values())
    maximum = max(x.max_delta for x in panels.values())
    paired = sum(x.paired for x in panels.values())
    alt_flips = sum(x.changed_alt for x in panels.values())
    panel_rows, method_rows = [], []
    for key in PANELS:
        row = panels[key]
        panel_rows.append([key, row.total, f"{row.max_delta:.8f}", row.changed, row.original, row.repeated])
    for code in METHODS:
        row = methods[code]
        method_rows.append([title(code), row.original, row.repeated, row.aromatic])
    return page("Does the evaluation platform change the result?", [
        f"The two platforms agreed on **{total-flips:,} of {total:,}** decisions at the 2 Å cutoff. "
        f"The largest absolute change in RMSD was "
        f"{maximum:.8f} Å. This check covers {len(METHODS)} Trim configurations on the same "
        f"{len(study.cases):,} primary cases each.",
        "We used the same predicted structures, reference files and scoring software on Linux "
        "x86-64 and macOS arm64. For PoseX, each platform independently repeated the pocket alignment "
        "in PyMOL 3.0.0. Every comparison checks the case, configuration and first-pose hash. "
        "The 20 physical checks retain their original Linux values. Both platforms apply the 2 Å "
        "cutoff directly to unrounded distances.",
        "The [Linux binary comparison](LINUX.md) asks a different question. It repeats docking with "
        "different executables, which can produce different poses.",
        "## Standard RMSD by panel",
        table(["Panel", "Distances", "Largest change (Å)", "2 Å flips", "Linux hits", "Replay hits"],
              panel_rows),
        "## Standard and aromatic RMSD",
        "The first two hit columns use the same standard RMSD. The final column changes only the "
        "treatment of aromatic bonds during the macOS replay. All three require the 20 physical "
        "checks to pass. The main comparison and the profile selector use the Linux hits.",
        table(["Setting", "Linux hits", "Replay hits", "Replay with aromatic matching"],
              method_rows),
        f"We had also evaluated aromatic matching on Linux for four settings. The two platforms "
        f"agreed at 2 Å for {paired-alt_flips:,} of those {paired:,} pairs. "
        "[Aromatic check including other engines](COMPARISON.md#does-aromatic-bond-assignment-change-the-comparison)",
        "[Replayed distances](replay.csv.gz) · [How to reproduce](README.md#verify-the-first-poses)",
        f"SHA-256 of the compressed CSV is `{checksum}`.",
    ])
