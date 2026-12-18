#!/usr/bin/env python3
"""Check saved Fixed Dock Astex and PoseBusters panel poses with the redock profile."""

import argparse
from collections import Counter, defaultdict
from importlib.metadata import version
import json
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from posebusters import PoseBusters
from rdkit import Chem

from astex import DATA as ASTEX_DATA, choose_case
from posebusters_panel import DATA as POSEBUSTERS_DATA
from run import METALS, PROJECT, alternate_sites, complex_inputs, fixed_poses, pdb_atom, read_ccd, rows


def conditioning_molecule(receptor_path, atom_sites, prediction, chain=""):
    block = gemmi.cif.read_file(str(receptor_path)).sole_block()
    polymers = dict(rows(block, "_entity_poly.", ("entity_id", "type")))
    author_chains = {site[13] for site in atom_sites if site[4] == chain
                     and polymers.get(site[5], "").startswith("polypeptide(")}
    groups = defaultdict(list)
    for site in atom_sites:
        protein = polymers.get(site[5], "").startswith("polypeptide(") or (not polymers and site[0] == "ATOM")
        metal = site[0] == "HETATM" and site[1].upper() in METALS
        protein = protein and (not chain or site[4] == chain)
        metal = metal and (not chain or site[13] in author_chains)
        if protein or metal:
            copy = list(site)
            copy[0] = "ATOM" if protein else "HETATM"
            groups[site[4], site[6], site[15]].append(copy)
    selected = [site for group in groups.values() for site in alternate_sites(group)]
    # PoseBusters only uses receptor atoms within 6 Å of the prediction.
    coordinates = prediction.GetConformer().GetPositions()
    minimum = coordinates.min(axis=0) - 6.01
    maximum = coordinates.max(axis=0) + 6.01
    sites = np.asarray([site[8:11] for site in selected], dtype=float)
    nearby = ((sites >= minimum) & (sites <= maximum)).all(axis=1)
    crop = [site for site, keep in zip(selected, nearby) if keep]
    if any(site[0] == "ATOM" for site in crop):
        selected = crop
    pdb = "".join(pdb_atom(site, i) for i, site in enumerate(selected, 1)) + "END\n"
    return Chem.MolFromPDBBlock(pdb, sanitize=False, removeHs=False, proximityBonding=False)


def evaluate(row, buster, data_directory=ASTEX_DATA):
    entry, component = row["entry"], row["component"]
    case = choose_case(entry, component, data_directory)
    args = row["command"]
    full, _ = read_ccd(Path(args[args.index("--ligand") + 1]))
    remove_h = Chem.RemoveHsParameters()
    remove_h.removeIsotopes = True
    remove_h.removeDefiningBondStereo = True
    heavy = Chem.RemoveHs(full, remove_h)
    receptor_path, reference, _, atom_sites = complex_inputs(case, heavy)
    candidates = fixed_poses(Path(args[args.index("--out") + 1]), full)
    predicted = candidates[0]
    protein = conditioning_molecule(receptor_path, atom_sites, predicted, row["receptor_chain"])
    checks = buster.bust(predicted, reference, protein).iloc[0]
    # Score physical validity independently from proximity to the crystal pose.
    checks = {name: None if pd.isna(value) else bool(value)
              for name, value in checks.items() if not name.startswith("rmsd_")}
    return {"entry": entry, "component": component, "seed": row["seed"], "top1_rmsd": row["top1_rmsd"],
            "valid": bool(checks) and all(result is True for result in checks.values()), "checks": checks}


def summarize(results):
    measured = [row for row in results if "error" not in row]
    failed = Counter(name for row in measured for name, value in row["checks"].items() if value is False)
    missing = Counter(name for row in measured for name, value in row["checks"].items() if value is None)
    return {
        "entries": len(results),
        "evaluated": len(measured),
        "all_checks_pass": sum(row["valid"] for row in measured),
        "all_checks_pass_and_top1_rmsd_under_2_angstrom": sum(
            row["valid"] and row["top1_rmsd"] < 2.0 for row in measured),
        "failure_counts": dict(failed.most_common()),
        "unavailable_check_counts": dict(missing.most_common()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=PROJECT / "build-benchmark/astex-fixed/results.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", nargs="+")
    parser.add_argument("--skip-energy", action="store_true", help="Omit the UFF energy ratio check")
    args = parser.parse_args()
    source = json.loads(args.report.read_text())
    data_directory = POSEBUSTERS_DATA if "dataset_manifest_sha256" in source else ASTEX_DATA
    binaries = source.get("binaries") or source["settings"].get("binaries", {})
    if set(binaries) != {"fixed"}:
        parser.error("--report requires a Fixed Dock Astex or PoseBusters subpanel report")
    buster = PoseBusters(config="redock", max_workers=0)
    for module in buster.config["modules"]:
        if module["function"] == "energy_ratio":
            module["parameters"]["num_threads"] = 1
    if args.skip_energy:
        buster.config["modules"] = [
            module for module in buster.config["modules"] if module["function"] != "energy_ratio"
        ]
    results = []
    for row in source["results"]:
        if args.case and row["entry"] not in args.case:
            continue
        try:
            if "error" in row:
                result = {"entry": row["entry"], "seed": row["seed"], "error": row["error"]}
            else:
                result = evaluate(row, buster, data_directory)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            result = {"entry": row["entry"], "seed": row["seed"], "error": str(error)}
        results.append(result)
        if "error" in result:
            print(row["entry"], "ERROR", result["error"], flush=True)
        else:
            failures = [name for name, value in result["checks"].items() if value is not True]
            print(row["entry"], f'{result["top1_rmsd"]:.3f} Å',
                  ", ".join(failures) if failures else "pass", flush=True)
    totals = summarize(results)
    report = {"posebusters": version("posebusters"), "rdkit": version("rdkit"), "profile": "redock",
              "skip_energy": args.skip_energy, "native_report": str(args.report),
              "binaries": binaries,
              "conditioning": "First RCSB model, requested chain or all polypeptides and associated metals, "
                              "original coordinate frame, "
                              "receptor within the pose bounding box plus 6.01 Å",
              "totals": totals, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
