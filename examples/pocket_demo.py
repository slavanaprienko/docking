"""Reproduce the two-receptor example using the bundled human carbonic anhydrase structures."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
COMPLEXES = (
    ("3HS4", "benchmarks/structures/3HS4.cif", "D", "benchmarks/components/AZM.cif"),
    ("1OQ5", "benchmarks/astex/structures/1OQ5.cif", "C", "benchmarks/astex/components/CEL.cif"),
)
ANALOG = "CCC(=O)Nc1nnc(S(N)(=O)=O)s1"


def invoke(module, *args):
    command = [sys.executable, "-m", "fixed_dock." + module, *map(str, args)]
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for the two pockets and runs")
    parser.add_argument("--archive-binary", type=Path, help="Path to fixed-dock-pose-archive")
    parser.add_argument("--save-archives", action="store_true", help="Also keep the unfiltered pose pools")
    args = parser.parse_args()
    destination = args.out_dir.resolve()
    if destination.exists():
        parser.error("Choose a new output directory")
    binary = ["--archive-binary", args.archive_binary.resolve()] if args.archive_binary else []
    keep = ["--save-archives"] if args.save_archives else []
    templates, queries, runs = [], [], []
    for _, receptor, instance, ligand in COMPLEXES:
        templates.extend(["--template", receptor, "A", instance, ligand])
        queries.extend(["--ligand", ligand])
    queries.extend(["--ligand", "examples/ligands.smi", "--smiles", ANALOG])

    for name, receptor, instance, _ in COMPLEXES:
        pocket = destination / ("pocket-" + name)
        docked = destination / ("run-" + name)
        invoke("history", "prepare", "--receptor", receptor, "--chain", "A",
               "--cocrystal-instance", instance, *templates, "--out-dir", pocket)
        invoke("history", "dock", "--pocket", pocket, *queries, *binary, *keep,
               "--guided", "--contact-prior", "--out-dir", docked)
        runs.extend(["--run", docked])

    ensemble = destination / "ensemble"
    invoke("ensemble", *runs, "--out-dir", ensemble)
    result = json.loads((ensemble / "ensemble.json").read_text(encoding="utf-8"))
    if result["ranked"] != 9 or result["requested"] != 9:
        raise RuntimeError(f"Incomplete example. Inspect the scores.tsv files in {destination}")
    print(f"Saved {result['poses']} poses for nine ligands in {ensemble / 'ensemble.sdf'}")
    print(f"Match each pose to its receptor using {ensemble / 'ensemble.tsv'}")


if __name__ == "__main__":
    main()
