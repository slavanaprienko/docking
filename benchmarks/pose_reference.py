#!/usr/bin/env python3
"""Measure in-frame docking RMSD against complete deposited ligand alternatives."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import gemmi
from rdkit import Chem
from rdkit.Chem.rdMolAlign import CalcRMS

from run import ATOM_FIELDS, fixed_poses, place, read_ccd, rows


def deposited_poses(block, molecule, component, label_asym_id, auth_seq_id=None, ins_code=""):
    """Return complete conformers and incomplete alternatives for one ligand residue."""
    atom_sites = list(rows(block, "_atom_site.", ATOM_FIELDS))
    if not atom_sites:
        raise ValueError("Structure has no atom sites")
    first_model = atom_sites[0][12]
    residues = defaultdict(list)
    for site in atom_sites:
        if site[4] != label_asym_id or site[3] != component or site[12] != first_model:
            continue
        if site[1].upper() in ("H", "D") or float(site[11]) <= 0:
            continue
        residue = (site[14], site[15])
        if auth_seq_id is None or residue == (auth_seq_id, ins_code):
            residues[residue].append(site)
    if len(residues) != 1:
        raise ValueError(f"Expected one {component} residue at label_asym_id {label_asym_id}, found {len(residues)}")

    sites = next(iter(residues.values()))
    alternatives = sorted({site[7] for site in sites if site[7]}) or [""]
    names = [atom.GetProp("ccd_name") for atom in molecule.GetAtoms()]
    complete, incomplete = {}, {}
    for alt in alternatives:
        coords = {}
        for site in sites:
            if site[7] not in ("", alt):
                continue
            name = site[2]
            if name in coords:
                raise ValueError(f"Duplicate atom {name} in ligand alternative {alt!r}")
            point = tuple(map(float, site[8:11]))
            if not all(map(math.isfinite, point)):
                raise ValueError(f"Nonfinite coordinate for ligand atom {name}")
            coords[name] = point
        missing, unexpected = sorted(set(names) - coords.keys()), sorted(coords.keys() - set(names))
        if missing or unexpected:
            incomplete[alt] = dict(missing=missing, unexpected=unexpected)
            continue
        complete[alt] = place(molecule, [coords[name] for name in names])
    if not complete:
        raise ValueError(f"No complete ligand alternative for {component}: {incomplete}")
    return complete, incomplete


def compare(poses, references):
    """Return in-frame RMSDs per prediction in the original ranked order."""
    ranked = []
    for prediction in poses:
        distances = {alt: CalcRMS(prediction, reference, symmetrizeConjugatedTerminalGroups=True)
                     for alt, reference in references.items()}
        best = min(distances, key=distances.__getitem__)
        ranked.append(dict(rmsd_A=distances[best], best_alternate=best, alternatives_A=distances))
    return ranked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", type=Path, required=True, help="Experimental PDBx/mmCIF deposition")
    parser.add_argument("--component", type=Path, required=True, help="Official CCD record for the observed ligand")
    parser.add_argument("--label-asym-id", required=True, help="Deposited ligand instance label_asym_id")
    parser.add_argument("--auth-seq-id", help="Residue number when the label contains multiple instances")
    parser.add_argument("--ins-code", default="", help="Residue insertion code for --auth-seq-id")
    parser.add_argument("--query", type=Path, help="Original docking ligand input when different from --component")
    parser.add_argument("--poses", type=Path, required=True, help="Ranked Fixed Dock mmCIF poses in the deposited frame")
    args = parser.parse_args()
    if args.ins_code and args.auth_seq_id is None:
        parser.error("--ins-code requires --auth-seq-id")

    heavy = Chem.RemoveHsParameters()
    heavy.removeIsotopes = True
    heavy.removeDefiningBondStereo = True
    experimental = gemmi.cif.read_file(str(args.structure)).sole_block()
    component = gemmi.cif.read_file(str(args.component)).sole_block().name
    reference = Chem.RemoveHs(read_ccd(args.component)[0], heavy)
    query = read_ccd(args.query or args.component)[0]
    if Chem.MolToSmiles(Chem.RemoveHs(query, heavy)) != Chem.MolToSmiles(reference):
        raise ValueError("The query and reference CCD describe different heavy-atom molecules")
    references, incomplete = deposited_poses(experimental, reference, component, args.label_asym_id,
                                            args.auth_seq_id, args.ins_code)
    poses = [Chem.RemoveHs(pose, heavy) for pose in fixed_poses(args.poses, query)]
    if not poses:
        raise ValueError("No ranked poses in input")
    ranked = compare(poses, references)
    print(json.dumps(dict(entry=experimental.name, component=component, label_asym_id=args.label_asym_id,
                          complete_alternates=list(references), incomplete_alternates=incomplete,
                          first_rmsd_A=ranked[0]["rmsd_A"], best9_rmsd_A=min(r["rmsd_A"] for r in ranked[:9]),
                          poses=ranked), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
