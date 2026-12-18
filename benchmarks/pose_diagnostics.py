#!/usr/bin/env python3
"""Compare saved and deposited poses under the native energy and MMFF strain."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

import gemmi
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem as mmff, rdMolAlign

from astex import choose_case
from run import complex_inputs, fixed_poses, read_ccd, rows


def heavy_only(molecule):
    options = Chem.RemoveHsParameters()
    options.removeIsotopes = True
    options.removeDefiningBondStereo = True
    return Chem.RemoveHs(molecule, options)


def option(command, name):
    return command[command.index(name) + 1] if name in command else ""


def native_scores(executable, command, poses):
    payload = [str(len(poses))]
    for pose in poses:
        payload.extend(" ".join(map(str, point)) for point in pose.GetConformer().GetPositions())
    center = command.index("--center")
    size = command.index("--size")
    result = subprocess.run(
        [str(executable), option(command, "--receptor"), option(command, "--chain"),
         option(command, "--ligand"), *command[center + 1:center + 4], *command[size + 1:size + 4]],
        input="\n".join(payload), capture_output=True, text=True, check=True,
    )
    scores = []
    for line in result.stdout.splitlines():
        interaction, clash, torsion, in_box = map(float, line.split())
        scores.append({"interaction": interaction, "clash": clash, "angular_upper_bound": torsion,
                       "in_box": bool(in_box)})
    if len(scores) != len(poses):
        raise ValueError("native score output does not match the pose count")
    return scores


def strain(pose, parameters):
    field = mmff.MMFFGetMoleculeForceField(pose, parameters)
    for atom in pose.GetAtoms():
        if atom.GetAtomicNum() > 1:
            field.MMFFAddPositionConstraint(atom.GetIdx(), 0.10, 100.0)
    field.Initialize()
    status = field.Minimize(maxIts=300)
    # Evaluate the molecular energy at the relaxed coordinates without restraints.
    return mmff.MMFFGetMoleculeForceField(pose, parameters).CalcEnergy(), status


def compare(row, executable):
    entry = row["entry"]
    if "pose_rmsd" not in row:
        return {"entry": entry, "unavailable": row.get("error", "no poses")}
    command = row["command"]
    input_path = Path(option(command, "--ligand"))
    full, _ = read_ccd(input_path)
    heavy = heavy_only(full)
    case = choose_case(entry, row["component"], input_path.parent.parent)
    crystal = complex_inputs(case, heavy)[1]
    path = Path(option(command, "--out"))
    poses = fixed_poses(path, full)
    heavy_poses = [heavy_only(pose) for pose in poses]
    rmsds = [rdMolAlign.CalcRMS(pose, crystal, symmetrizeConjugatedTerminalGroups=True)
             for pose in heavy_poses]
    if len(rmsds) != len(row["pose_rmsd"]) or any(
        abs(rmsd - stored) > 1e-5 for rmsd, stored in zip(rmsds, row["pose_rmsd"])
    ):
        raise ValueError(f"{entry}: pose RMSD mismatch")
    block = gemmi.cif.read_file(str(path)).sole_block()
    by_rank = {int(model): float(energy) for model, energy in
               rows(block, "_fixed_dock_pose.", ("model_id", "score"))}
    saved_energy = [by_rank[rank] for rank in range(1, len(poses) + 1)]
    terms = native_scores(executable, command, [*heavy_poses, crystal])
    for energy, term in zip(saved_energy, terms):
        residual = energy - term["interaction"] - term["clash"]
        # Pose coordinates and energies in the archived CIF are rounded.
        if residual < -0.04 or residual > term["angular_upper_bound"] + 0.04:
            raise ValueError(f"{entry}: saved native energy outside torsion bounds: {residual}")
    ref = terms[-1]
    delta = ref["interaction"] + ref["clash"] - min(saved_energy)
    result = {
        "entry": entry, "near_native": [i + 1 for i, rmsd in enumerate(rmsds) if rmsd < 2],
        "reference_terms": ref, "reference_minus_best_pose": [delta, delta + ref["angular_upper_bound"]],
        "saved_scores": saved_energy, "pose_rmsd": rmsds, "pose_terms": terms[:-1],
    }
    if not mmff.MMFFHasAllMoleculeParams(full):
        return result
    start = time.perf_counter()
    parameters = mmff.MMFFGetMoleculeProperties(full, mmffVariant="MMFF94s")
    measured = [strain(pose, parameters) for pose in poses]
    energies = [energy for energy, _ in measured]
    # Keep the correction bounded and fixed before evaluating either panel.
    low = min(energies)
    scores = [base + min(5, 0.2 * (energy - low)) for base, energy in zip(saved_energy, energies)]
    result.update({"mmff_seconds": time.perf_counter() - start, "mmff_energies": energies,
                   "mmff_status": [status for _, status in measured],
                   "strain_rerank": sorted(range(1, len(poses) + 1), key=lambda i: scores[i - 1])})
    return result


def summarize(details):
    measured = [row for row in details if "near_native" in row]
    summary = {"cases": len(measured), "rank1": sum(1 in r["near_native"] for r in measured),
               "any_near_native": sum(bool(r["near_native"]) for r in measured)}
    for name, cases in (
        ("ranked_first", [r for r in measured if 1 in r["near_native"]]),
        ("buried_hit", [r for r in measured if r["near_native"] and 1 not in r["near_native"]]),
        ("no_hit", [r for r in measured if not r["near_native"]]),
    ):
        in_box = [r for r in cases if r["reference_terms"]["in_box"]]
        summary[name] = {
            "cases": len(cases),
            "reference_strictly_better": sum(r["reference_minus_best_pose"][1] < -0.04 for r in in_box),
            "reference_strictly_worse": sum(r["reference_minus_best_pose"][0] > 0.04 for r in in_box),
            "reference_out_of_box": len(cases) - len(in_box),
        }
    valid = [r for r in measured if "strain_rerank" in r]
    if valid:
        summary["mmff"] = {
            "cases": len(valid),
            "rank1_original": sum(1 in r["near_native"] for r in valid),
            "rank1_reranked": sum(r["strain_rerank"][0] in r["near_native"] for r in valid),
            "gains": [r["entry"] for r in valid if 1 not in r["near_native"]
                      and r["strain_rerank"][0] in r["near_native"]],
            "losses": [r["entry"] for r in valid if 1 in r["near_native"]
                       and r["strain_rerank"][0] not in r["near_native"]],
            "median_ms": 1000 * statistics.median(r["mmff_seconds"] for r in valid),
            "poses_unconverged": sum(r["mmff_status"].count(1) for r in valid),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--eligible", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.eligible.read_text())
    allowed = set(data["eligible"]) if "eligible" in data else {r["entry"] for r in data["cases"]}
    details = [compare(row, args.native) for row in json.loads(args.report.read_text())["results"]
               if row["entry"] in allowed]
    report = {"rdkit": rdBase.rdkitVersion, "inputs": str(args.report),
              "inputs_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
              "eligible": str(args.eligible), "summary": summarize(details), "cases": details}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
