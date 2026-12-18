"""Compare search profiles with identical ligand inputs and pocket perturbations."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolAlign import CalcRMS

from run import Case, HERE, PROJECT, complex_inputs, fixed_poses, read_ccd


SPLIT = ["--starts", "72", "--box-restart", "24"]
DIVERSE = ["--diverse-conformers"]
WEIGHTS = ["--score-weights", str(HERE / "weights/casf-two-range.fdweights")]
PROFILES = {
    "base": [],
    "split": SPLIT,
    "diverse": DIVERSE,
    "balanced": SPLIT + DIVERSE,
    "relax": SPLIT + DIVERSE + ["--relax-box"],
    "weights_only": WEIGHTS,
    "weighted": SPLIT + DIVERSE + WEIGHTS,
    "staged": SPLIT + DIVERSE + WEIGHTS + ["--staged"],
}
DEFAULT_PROFILES = tuple(PROFILES)
PROFILES.update({
    "thorough": ["--thorough"],
    "thorough_fitted": ["--thorough", *WEIGHTS],
    "iterative_fitted": ["--iterative", *WEIGHTS],
})


def evaluate(entry, folder, binary, output, profiles, modes):
    case = Case(**{key: entry[key] for key in (
        "entry", "component", "ligand_chain", "ligand_sequence", "ligand_insertion", "receptor_chain"
    )}, data_directory=folder)
    ligand = folder / "components" / f"{case.component}.cif"
    receptor = folder / "structures" / f"{case.entry}.cif"
    for path in (ligand, receptor):
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry[path.parent.name + "_sha256"]:
            raise ValueError(f"Input differs from frozen manifest: {path}")
    mol = Chem.RemoveHs(read_ccd(ligand)[0])
    _, reference, centroid, _ = complex_inputs(case, mol)
    for seed in (1, 2, 3):
        direction = np.random.default_rng(int(case.entry, 36) + seed).normal(size=3)
        for offset in (0, 3):
            center = np.asarray(centroid) + offset * direction / np.linalg.norm(direction)
            for name in profiles:
                subprocess.run([
                    str(binary), "--receptor", str(receptor), "--chain", case.receptor_chain,
                    "--ligand", str(ligand), "--center", *map("{:.6f}".format, center),
                    "--size", "20", "20", "20", "--threads", "4", "--seed", str(seed),
                    "--modes", str(modes), "--out", str(output), *PROFILES[name],
                ], check=True, stdout=subprocess.DEVNULL)
                rms = [CalcRMS(pose, reference, symmetrizeConjugatedTerminalGroups=True)
                       for pose in fixed_poses(output, mol)]
                yield case.entry, seed, offset, name, int(rms[0] < 2), int(min(rms[:9]) < 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=PROJECT / "build/fixed-dock")
    parser.add_argument("--second-data", type=Path, help="Include second panel from this input directory")
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILES), default=DEFAULT_PROFILES)
    parser.add_argument("--modes", type=int, choices=(9, 36), default=9)
    args = parser.parse_args()
    panels = [("subpanel", HERE / "posebusters-v2-subpanel")]
    if args.second_data:
        panels.append(("second", args.second_data))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("panel", "entry", "seed", "offset", "profile", "top1", "top9"))
    with TemporaryDirectory() as work:
        for panel, folder in panels:
            manifest = HERE / "datasets" / f"posebusters-v2-{panel}.json"
            for entry in json.loads(manifest.read_text())["cases"]:
                for row in evaluate(entry, folder, args.binary, Path(work) / "poses.cif", args.profiles, args.modes):
                    writer.writerow((panel, *row))


if __name__ == "__main__":
    main()
