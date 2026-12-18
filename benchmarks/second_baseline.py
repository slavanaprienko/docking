#!/usr/bin/env python3
"""Run native Smina or rDock redocking on the shared CCD/PDB cases."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from rdkit import Chem
from rdkit.Chem import rdMolAlign

import run as shared


BASELINES = shared.PROJECT / "build-baselines"


def heavy_atom_molecule(mol):
    parameters = Chem.RemoveHsParameters()
    parameters.removeIsotopes = True
    parameters.removeDefiningBondStereo = True
    return Chem.RemoveHs(mol, parameters)


def run_command(command, log, **kwargs):
    start = time.perf_counter()
    process = subprocess.run(
        [str(arg) for arg in command], capture_output=True, text=True, timeout=180, **kwargs
    )
    elapsed = time.perf_counter() - start
    log.write_text(process.stdout + process.stderr)
    if process.returncode:
        raise RuntimeError(f"{command[0]} exited {process.returncode}. See {log}")
    return elapsed


def ligand_poses(path, mol, full_mol, source, modes):
    if path.suffix == ".pdbqt":
        if not path.is_file():
            raise RuntimeError(f"No poses written to {path}")
        contents = path.read_text()
        if "REMARK INDEX MAP" not in contents:
            # Smina's PDBQT output preserves serials but drops Meeko's custom remarks.
            atom_map = [line for line in source.read_text().splitlines() if line.startswith("REMARK INDEX MAP")]
            path.write_text("\n".join(atom_map) + "\n" + contents)
        return shared.vina_poses(path, mol, full_mol)[:modes]

    if not path.is_file():
        raise RuntimeError(f"No poses written to {path}")
    values = []
    for pose in Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False):
        if pose is None:
            raise RuntimeError(f"Invalid SDF pose in {path}")
        values.append((float(pose.GetProp("SCORE")), rdock_coordinates(mol, pose)))
    distinct = []
    for _, pose in sorted(values, key=lambda scored: scored[0]):
        if all(rmsd(pose, selected) >= 1 for selected in distinct):
            distinct.append(pose)
            if len(distinct) == modes:
                break
    return distinct


def rdock_coordinates(template, pose):
    # rDock's SD writer can leave formal charge out of an otherwise valid
    # pose record. Validate the retained heavy graph before using CCD chemistry.
    heavy = [atom.GetIdx() for atom in pose.GetAtoms() if atom.GetAtomicNum() != 1]
    symbols = [pose.GetAtomWithIdx(index).GetAtomicNum() for index in heavy]
    if symbols != [atom.GetAtomicNum() for atom in template.GetAtoms()]:
        raise RuntimeError("rDock heavy atom order differs from the CCD input")
    order = {source: heavy_index for heavy_index, source in enumerate(heavy)}
    output_bonds = {
        frozenset((order[bond.GetBeginAtomIdx()], order[bond.GetEndAtomIdx()]))
        for bond in pose.GetBonds()
        if bond.GetBeginAtomIdx() in order and bond.GetEndAtomIdx() in order
    }
    input_bonds = {
        frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())) for bond in template.GetBonds()
    }
    if output_bonds != input_bonds:
        raise RuntimeError("rDock heavy atom connectivity differs from the CCD input")
    conformer = pose.GetConformer()
    return shared.place(template, [conformer.GetAtomPosition(index) for index in heavy])


def rmsd(pose, reference):
    return rdMolAlign.CalcRMS(pose, reference, symmetrizeConjugatedTerminalGroups=True)


def smina_inputs(case, full_mol, atom_sites, directory):
    start = time.perf_counter()
    receptor, ligand, missing = shared.prepare_vina(case, full_mol, atom_sites, directory)
    return receptor, ligand, {"prep_seconds": time.perf_counter() - start, "omitted_residues": missing}


def rdock_inputs(case, full_mol, atom_sites, center, directory, root):
    start = time.perf_counter()
    protein = directory / "receptor.pdb"
    protein.write_text(shared.receptor_pdb(case, atom_sites))
    receptor = directory / "receptor.mol2"
    ligand = directory / "ligand.sdf"
    run_command(["obabel", protein, "-O", receptor, "-p", "7.4"],
                directory / "obabel.log")
    if not receptor.is_file() or not receptor.stat().st_size:
        raise RuntimeError(f"Open Babel wrote no receptor. See {directory / 'obabel.log'}")
    with Chem.SDWriter(str(ligand)) as writer:
        writer.write(full_mol)

    point = ",".join(f"{x:.6f}" for x in center)
    prm = directory / "system.prm"
    prm.write_text(
        "RBT_PARAMETER_FILE_V1.00\n"
        f"TITLE {case.entry}\n"
        "RECEPTOR_FILE receptor.mol2\n"
        "SECTION MAPPER\n"
        "  SITE_MAPPER RbtSphereSiteMapper\n"
        f"  CENTER ({point})\n"
        f"  RADIUS {case.box_width / 2:.1f}\n"
        "  SMALL_SPHERE 1.5\n"
        "  LARGE_SPHERE 4.0\n"
        "  MIN_VOLUME 100\n"
        "  MAX_CAVITIES 99\n"
        "  GRIDSTEP 0.5\n"
        "END_SECTION\n"
        "SECTION CAVITY\n"
        "  SCORING_FUNCTION RbtCavityGridSF\n"
        "  WEIGHT 1.0\n"
        "END_SECTION\n"
    )
    env = os.environ | {
        "RBT_ROOT": str(root), "RBT_HOME": str(directory),
        "DYLD_LIBRARY_PATH": str(root / "lib"),
    }
    prep_seconds = time.perf_counter() - start
    (directory / "system.as").unlink(missing_ok=True)
    grid_seconds = run_command([root / "bin/rbcavity", "-r", prm.name, "-was"],
                               directory / "cavity.log", cwd=directory, env=env)
    if not (directory / "system.as").is_file():
        raise RuntimeError(f"No cavity written. See {directory / 'cavity.log'}")
    return prm, ligand, env, {"prep_seconds": prep_seconds, "cavity_seconds": grid_seconds}


def benchmark_case(args, case):
    directory = args.output / case.entry
    directory.mkdir(parents=True, exist_ok=True)
    ccd = shared.HERE / "components" / f"{case.component}.cif"
    full_mol, _ = shared.read_ccd(ccd)
    mol = heavy_atom_molecule(full_mol)
    _, crystal, center, atom_sites = shared.complex_inputs(case, mol)

    try:
        if args.engine == "smina":
            receptor, ligand, prep = smina_inputs(case, full_mol, atom_sites, directory)
        else:
            receptor, ligand, env, prep = rdock_inputs(case, full_mol, atom_sites, center, directory, args.rdock)
        prep_error = None
    except (RuntimeError, ValueError, OSError, KeyError, subprocess.TimeoutExpired) as error:
        prep_error = str(error)

    results = []
    for seed in args.seeds:
        row = {"entry": case.entry, "component": case.component, "engine": args.engine,
               "seed": seed, "center": center, "threads": args.threads}
        results.append(row)
        try:
            if prep_error:
                raise RuntimeError(prep_error)
            destination = directory / f"{args.engine}-{seed}"
            row.update(prep)
            if args.engine == "smina":
                destination = destination.with_suffix(".pdbqt")
                command = [args.smina, "--receptor", receptor, "--ligand", ligand,
                           "--cpu", args.threads, "--seed", seed, "--num_modes", args.modes,
                           "--exhaustiveness", args.smina_exhaustiveness, "--out", destination]
                for axis, coordinate in zip("xyz", center):
                    command.extend([f"--center_{axis}", f"{coordinate:.6f}", f"--size_{axis}", case.box_width])
                settings = {}
                row["box"] = [case.box_width] * 3
            else:
                command = [args.rdock / "bin/rbdock", "-r", receptor.name, "-i", ligand.name,
                           "-o", destination.name, "-p", "dock.prm", "-n", args.rdock_runs, "-s", seed]
                destination = destination.with_suffix(".sd")
                settings = {"cwd": directory, "env": env}
                row["radius"] = case.box_width / 2
            row["command"] = [str(arg) for arg in command]
            timings = []
            for repeat in range(args.repeats):
                destination.unlink(missing_ok=True)
                timings.append(run_command(command, directory / f"{args.engine}-{seed}-{repeat}.log", **settings))
            row.update({"wall_seconds": statistics.median(timings), "wall_trials": timings})
            poses = ligand_poses(destination, mol, full_mol, ligand, args.modes)
            if not poses:
                raise RuntimeError(f"No valid poses in {destination}")
            errors = [rmsd(pose, crystal) for pose in poses]
            row.update({"top1_rmsd": errors[0], "best_rmsd": min(errors), "pose_rmsd": errors})
            print(f"{case.entry} {args.engine} seed {seed} {row['wall_seconds']:.4f}s "
                  f"top1 {errors[0]:.3f} Å best {min(errors):.3f} Å ({len(errors)} poses)", flush=True)
        except (RuntimeError, ValueError, OSError, KeyError, subprocess.TimeoutExpired) as error:
            row["error"] = str(error)
            print(f"{case.entry} {args.engine} seed {seed} ERROR {error}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("smina", "rdock"), default="smina")
    parser.add_argument("--smina", type=Path, default=BASELINES / "native/bin/smina")
    parser.add_argument("--rdock", type=Path, default=BASELINES / "rdock-src")
    parser.add_argument("--smina-exhaustiveness", type=int, default=8)
    parser.add_argument("--rdock-runs", type=int, default=50)
    parser.add_argument("--panel", choices=("development", "holdout", "all"), default="development")
    parser.add_argument("--case", choices=[case.entry for case in (*shared.CASES, *shared.HOLDOUT_CASES)],
                        nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--modes", type=int, default=9)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.rdock = args.rdock.resolve()
    args.smina = args.smina.resolve()
    args.output = (args.output or BASELINES / f"results-{args.engine}").resolve()
    if min(args.smina_exhaustiveness, args.rdock_runs, args.modes, args.repeats, args.threads, *args.seeds) < 1:
        parser.error("budgets, repeats, seed and worker count must be positive")
    if args.engine == "rdock" and args.threads != 1:
        parser.error("rDock runs each ligand on one CPU")
    records = []
    cases = {"development": shared.CASES, "holdout": shared.HOLDOUT_CASES,
             "all": (*shared.CASES, *shared.HOLDOUT_CASES)}[args.panel]
    for case in cases:
        if args.case is None or case.entry in args.case:
            records.extend(benchmark_case(args, case))
    totals = shared.summarize(records)
    report = args.output / "results.json"
    method = {
        "smina": "Meeko-prepared receptor and CCD ideal ligand; rectangular search box.",
        "rdock": "Open Babel pH 7.4 receptor; CCD ideal ligand; spherical cavity search; "
                 "poses ranked by SCORE and clustered at 1 Å symmetry-corrected RMSD after timing.",
    }[args.engine]
    report.write_text(json.dumps({"method": method, "totals": totals, "results": records}, indent=2) + "\n")
    print(json.dumps(totals, indent=2))
    print(report)


if __name__ == "__main__":
    main()
