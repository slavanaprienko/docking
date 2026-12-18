#!/usr/bin/env python3
"""Measure RDKit conformer generation and crystal-shape coverage."""

import argparse
import json
from pathlib import Path
import time

from rdkit import Chem, rdBase
from rdkit.Chem import rdDistGeom, rdMolAlign

from run import CASES, HERE, HOLDOUT_CASES, complex_inputs, read_ccd


def measure(case, budget, seed):
    full, _ = read_ccd(HERE / "components" / f"{case.component}.cif")
    remove_h = Chem.RemoveHsParameters()
    remove_h.removeIsotopes = True
    remove_h.removeDefiningBondStereo = True
    ideal = Chem.RemoveHs(full, remove_h)
    _, crystal, _, _ = complex_inputs(case, ideal)
    ideal_rmsd = rdMolAlign.GetBestRMS(ideal, crystal)

    options = rdDistGeom.ETKDGv3()
    options.randomSeed = seed
    options.numThreads = 1
    options.useSmallRingTorsions = True
    options.pruneRmsThresh = 0.35
    started = time.perf_counter()
    conformer_ids = list(rdDistGeom.EmbedMultipleConfs(full, budget, options))
    seconds = time.perf_counter() - started
    heavy = Chem.RemoveHs(full, remove_h)
    scores = [rdMolAlign.GetBestRMS(heavy, crystal, prbId=conf) for conf in conformer_ids]
    return {
        "entry": case.entry,
        "component": case.component,
        "conformers": len(scores),
        "etkdg_seconds": seconds,
        "ideal_aligned_rmsd_angstrom": ideal_rmsd,
        "best_etkdg_aligned_rmsd_angstrom": min(scores, default=None),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("development", "holdout"), default="development")
    parser.add_argument("--conformers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.conformers < 1:
        parser.error("--conformers must be positive")
    cases = CASES if args.panel == "development" else HOLDOUT_CASES
    results = [measure(case, args.conformers, args.seed) for case in cases]
    report = {"rdkit": rdBase.rdkitVersion, "seed": args.seed,
              "requested_conformers": args.conformers, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for result in results:
        best = result["best_etkdg_aligned_rmsd_angstrom"]
        best_text = f"{best:.3f} Å" if best is not None else "no conformers"
        print(f"{result['entry']} CCD {result['ideal_aligned_rmsd_angstrom']:.3f} Å, "
              f"ETKDG best {best_text}, {result['etkdg_seconds']:.4f} s")


if __name__ == "__main__":
    main()
