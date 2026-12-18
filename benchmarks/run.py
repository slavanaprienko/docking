#!/usr/bin/env python3
"""Redock CCD ideal conformers and compare them to their deposited poses."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

import gemmi
from rdkit import Chem
from rdkit.Chem import rdMolAlign


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ATOM_FIELDS = (
    "group_PDB", "type_symbol", "label_atom_id", "label_comp_id", "label_asym_id",
    "label_entity_id", "label_seq_id", "label_alt_id", "Cartn_x", "Cartn_y", "Cartn_z",
    "occupancy", "pdbx_PDB_model_num", "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code",
)
XYZ = ("Cartn_x", "Cartn_y", "Cartn_z")
METALS = {"MG", "MN", "ZN", "CA", "FE", "CU", "CO", "NI", "NA", "K"}


@dataclass(frozen=True)
class Case:
    entry: str
    component: str
    ligand_chain: str
    receptor_chain: str = "A"
    box_width: float = 20.0
    data_directory: Path = HERE
    ligand_sequence: str | None = None
    ligand_insertion: str = ""
    ligand_input: Path | None = None


CASES = (
    Case("3PTB", "BEN", "C"),
    Case("1IEP", "STI", "G"),
    Case("3HS4", "AZM", "D"),
    Case("5WIU", "AQD", "B"),
    Case("3MXF", "JQ1", "B"),
)
HOLDOUT_CASES = (
    Case("1M2Z", "DEX", "H"),
    Case("1R1H", "BIR", "F"),
    Case("1V48", "HA1", "D"),
    Case("1V4S", "MRK", "D"),
)


def rows(block, prefix, fields):
    for row in block.find(prefix, list(fields)):
        yield [gemmi.cif.as_string(value) for value in row]


def read_ccd(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    return read_ccd_block(block, path.name)


def read_ccd_block(block, source=None):
    """Read one ligand from either a single-component file or a CCD library."""
    builder = Chem.RWMol()
    by_name = {}
    coordinates = []
    atom_fields = (
        "atom_id", "type_symbol", "charge", "pdbx_model_Cartn_x_ideal",
        "pdbx_model_Cartn_y_ideal", "pdbx_model_Cartn_z_ideal",
    )
    for name, element, charge, *point in rows(block, "_chem_comp_atom.", atom_fields):
        if not all(point):
            raise ValueError(f"{source or block.name} lacks CCD ideal coordinates for atom {name}")
        if element.upper() == "D":
            atom = Chem.Atom(1)
            atom.SetIsotope(2)
        else:
            atom = Chem.Atom(element.capitalize())
        atom.SetFormalCharge(int(charge or 0))
        atom.SetProp("ccd_name", name)
        by_name[name] = builder.AddAtom(atom)
        coordinates.append(tuple(map(float, point)))
    orders = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE,
              "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}
    for a, b, order in rows(block, "_chem_comp_bond.", ("atom_id_1", "atom_id_2", "value_order")):
        builder.AddBond(by_name[a], by_name[b], orders[order])
    mol = builder.GetMol()
    Chem.SanitizeMol(mol)
    mol = place(mol, coordinates)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol, by_name


def place(mol, coordinates):
    placed = Chem.Mol(mol)
    placed.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(True)
    for index, point in enumerate(coordinates):
        conf.SetAtomPosition(index, tuple(point))
    placed.AddConformer(conf)
    return placed


def alternate_sites(sites):
    # Sum occupancies per residue alternative, then retain the selected
    # alternative plus common atom sites. Break ties by label.
    weights = defaultdict(float)
    for site in sites:
        if site[7]:
            weights[site[7]] += float(site[11])
    preferred = min(weights, key=lambda alt: (-weights[alt], alt)) if weights else ""
    seen = set()
    for site in sites:
        if site[7] not in ("", preferred) or site[2] in seen or float(site[11]) <= 0:
            continue
        seen.add(site[2])
        yield site


def complex_inputs(case, mol):
    path = case.data_directory / "structures" / f"{case.entry}.cif"
    block = gemmi.cif.read_file(str(path)).sole_block()
    atom_sites = list(rows(block, "_atom_site.", ATOM_FIELDS))
    first_model = atom_sites[0][12]
    atom_sites = [site for site in atom_sites if site[12] == first_model]
    ligand_sites = list(alternate_sites([
        site for site in atom_sites
        if site[4] == case.ligand_chain and site[3] == case.component and site[1] not in ("H", "D")
        and (case.ligand_sequence is None
             or (site[14], site[15]) == (case.ligand_sequence, case.ligand_insertion))
    ]))
    ref = {site[2]: tuple(map(float, site[8:11])) for site in ligand_sites}
    names = [atom.GetProp("ccd_name") for atom in mol.GetAtoms()]
    if set(names) != set(ref):
        raise ValueError(f"{case.entry}: CCD/reference heavy atoms differ: {set(names) ^ set(ref)}")
    coordinates = [ref[name] for name in names]
    center = tuple(statistics.mean(axis) for axis in zip(*coordinates))
    return path, place(mol, coordinates), center, atom_sites


def fixed_poses(path, mol):
    block = gemmi.cif.read_file(str(path)).sole_block()
    models = defaultdict(dict)
    fields = ("label_atom_id", *XYZ, "pdbx_PDB_model_num")
    for name, x, y, z, model in rows(block, "_atom_site.", fields):
        models[int(model)][name] = (float(x), float(y), float(z))
    names = [atom.GetProp("ccd_name") for atom in mol.GetAtoms()]
    return [place(mol, [model[name] for name in names]) for _, model in sorted(models.items())]


def pdb_atom(site, serial):
    record, symbol, name, resname, _, _, _, _, x, y, z, occupancy, _, chain, sequence, insertion = site
    if len(name) < 4 and len(symbol.strip()) == 1:
        name = " " + name
    return (
        f"{record:<6}{serial:5d} {name:<4} {resname:>3} {chain:1}{int(sequence):4d}{insertion or ' ':1}"
        f"   {float(x):8.3f}{float(y):8.3f}{float(z):8.3f}{float(occupancy):6.2f}"
        f"{0.0:6.2f}          {symbol:>2}\n"
    )


def receptor_pdb(case, atom_sites):
    receptor_chain = case.receptor_chain
    polymer_labels = ({receptor_chain} if receptor_chain else
                      {site[4] for site in atom_sites if site[0] == "ATOM"})
    author_chains = {site[13] for site in atom_sites if site[4] in polymer_labels}
    groups = defaultdict(list)
    for site in atom_sites:
        if site[4] in polymer_labels or (site[1].upper() in METALS
                                        and (not receptor_chain or site[13] in author_chains)):
            groups[site[4], site[14], site[15]].append(site)
    sites = [site for group in groups.values() for site in alternate_sites(group)]
    return "".join(pdb_atom(site, i) for i, site in enumerate(sites, 1)) + "END\n"


def prepare_vina(case, component, atom_sites, output):
    from meeko import MoleculePreparation, PDBQTWriterLegacy, Polymer

    pdb_lines = receptor_pdb(case, atom_sites).splitlines(keepends=True)
    protein, isolated_metals = [], []
    for line in pdb_lines:
        element = line[76:78].strip().capitalize()
        if line.startswith("HETATM") and element in ("Na", "K"):
            isolated_metals.append((line, element, 1))
        elif line.startswith("HETATM") and element == "Fe" and line[17:20] == "HEM":
            isolated_metals.append((line, element, 2))
        else:
            protein.append(line)
    polymer = Polymer.from_pdb_string("".join(protein), allow_bad_res=True)
    valid_residues = polymer.get_valid_monomers()
    periodic = Chem.GetPeriodicTable()
    # Vina supports these metal names directly. Meeko can leave their type
    # unset when it builds an ion template from the CCD on demand.
    for group in valid_residues.values():
        for atom in group.molsetup.atoms:
            if atom.atom_type is None and not atom.is_ignore and atom.atomic_num > 0:
                element = periodic.GetElementSymbol(atom.atomic_num)
                if element.upper() in METALS and not atom.graph:
                    atom.atom_type = element
    receptor, _ = PDBQTWriterLegacy.write_from_polymer(polymer)
    serial = sum(line.startswith(("ATOM  ", "HETATM")) for line in receptor.splitlines())
    # Keep the selected metal site when the organic cofactor has been removed.
    for line, element, charge in isolated_metals:
        serial += 1
        receptor += f"ATOM  {serial:5d}{line[11:66]}    {charge:+6.3f} {element}\n"
    missing = {}
    for res_id, group in polymer.monomers.items():
        if res_id not in valid_residues:
            missing[res_id] = group.input_resname
    output.mkdir(parents=True, exist_ok=True)
    receptor_path, ligand_path = output / "receptor.pdbqt", output / "ligand.pdbqt"
    receptor_path.write_text(receptor)
    setup, = MoleculePreparation().prepare(component)
    ligand, ok, error = PDBQTWriterLegacy.write_string(setup, add_index_map=True)
    if not ok:
        raise RuntimeError(error)
    ligand_path.write_text(ligand)
    return receptor_path, ligand_path, missing


def vina_poses(path, mol, full_mol):
    poses = []
    index_map = {}
    for line in path.read_text().splitlines():
        if line.startswith("REMARK INDEX MAP"):
            indexes = list(map(int, line.split()[3:]))
            index_map.update(zip(indexes[::2], indexes[1::2]))
    numbers = [index_map[atom.GetIdx() + 1] for atom in full_mol.GetAtoms() if atom.GetAtomicNum() != 1]
    model = {}
    for line in path.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            model[int(line[6:11])] = tuple(float(line[i:i + 8]) for i in (30, 38, 46))
        if line.startswith("ENDMDL"):
            poses.append(place(mol, [model[number] for number in numbers]))
            model = {}
    if model:
        poses.append(place(mol, [model[number] for number in numbers]))
    return poses


def receptor_coverage(input_pdb, prepared_pdbqt, crystal):
    def coordinates(line):
        return tuple(float(line[i:i + 8]) for i in (30, 38, 46))

    input_heavy = {coordinates(line) for line in input_pdb.splitlines()
                   if line.startswith(("ATOM  ", "HETATM")) and line[76:78].strip() not in ("H", "D")}
    prepared = {coordinates(line) for line in prepared_pdbqt.read_text().splitlines()
                if line.startswith(("ATOM  ", "HETATM"))}
    omitted = input_heavy - prepared
    crystal_points = crystal.GetConformer().GetPositions()
    return {
        "input_heavy_sites": len(input_heavy),
        "matching_heavy_sites": len(input_heavy) - len(omitted),
        "closest_omitted_site_to_crystal_angstrom": min(
            (math.dist(site, point) for site in omitted for point in crystal_points), default=None
        ),
    }


def executable_info(path):
    result = subprocess.run([str(path), "--version"], text=True, capture_output=True, timeout=5)
    return {"version": result.stdout.strip(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def command_time(command, log, timeout=180):
    started = time.perf_counter()
    completed = subprocess.run([str(arg) for arg in command], text=True, capture_output=True, timeout=timeout)
    seconds = time.perf_counter() - started
    log.write_text(completed.stdout + completed.stderr)
    if completed.returncode:
        raise RuntimeError(f"{command[0]} exited {completed.returncode}: {log}")
    return seconds, completed.stdout


def measure_case(args, case, engines):
    ccd = case.ligand_input or case.data_directory / "components" / f"{case.component}.cif"
    full_mol, _ = read_ccd(ccd)
    remove_h = Chem.RemoveHsParameters()
    remove_h.removeIsotopes = True
    remove_h.removeDefiningBondStereo = True
    mol = Chem.RemoveHs(full_mol, remove_h)
    receptor, crystal, center, atom_sites = complex_inputs(case, mol)
    box = [case.box_width] * 3
    center = [f"{c:.6f}" for c in center]
    directory = args.output / case.entry
    directory.mkdir(parents=True, exist_ok=True)
    measurements = []
    prep_error = None
    if "vina" in engines:
        try:
            start = time.perf_counter()
            receptor_pdbqt, ligand_pdbqt, missing = prepare_vina(case, full_mol, atom_sites, directory)
            vina_prep = time.perf_counter() - start
            coverage = receptor_coverage(receptor_pdb(case, atom_sites), receptor_pdbqt, crystal)
            if missing:
                print(f"{case.entry} Meeko omitted residues {missing}", flush=True)
        except (RuntimeError, ValueError, AttributeError) as error:
            prep_error = f"Vina preparation failed: {error}"

    for seed in args.seeds:
        for engine in engines:
            score = {"entry": case.entry, "component": case.component, "engine": engine,
                     "seed": seed, "center": center, "box": box, "threads": args.threads,
                     "ligand_chain": case.ligand_chain, "receptor_chain": case.receptor_chain,
                     "ligand_geometry": "ccd_ideal" if case.ligand_input is None else "posebusters_rdkit_start"}
            measurements.append(score)
            try:
                if engine == "fixed":
                    output = directory / f"fixed-{seed}.cif"
                    command = [
                        args.fixed, "--receptor", receptor, "--ligand", ccd,
                        "--center", *center, "--size", *box, "--threads", args.threads, "--seed", seed,
                        "--modes", args.modes, "--out", output, *args.fixed_arg,
                    ]
                    if case.receptor_chain:
                        command.extend(["--chain", case.receptor_chain])
                else:
                    if prep_error:
                        raise RuntimeError(prep_error)
                    output = directory / f"vina-{seed}.pdbqt"
                    command = [args.vina, "--receptor", receptor_pdbqt, "--ligand", ligand_pdbqt,
                               "--cpu", args.threads, "--seed", seed, "--num_modes", args.modes,
                               "--exhaustiveness", args.vina_exhaustiveness, "--out", output]
                    for axis, c, width in zip("xyz", center, box):
                        command.extend([f"--center_{axis}", c, f"--size_{axis}", width])
                    score["prep_seconds"] = vina_prep
                    score["omitted_residues"] = missing
                    score["receptor_coverage"] = coverage
                score["command"] = [str(arg) for arg in command]
                times, search, grid, prep = [], [], [], []
                for rep in range(args.repeats):
                    seconds, stdout = command_time(command, directory / f"{engine}-{seed}-{rep}.log")
                    times.append(seconds)
                    if engine == "fixed":
                        search.append(stage_seconds(stdout, "search"))
                        grid.append(stage_seconds(stdout, "Grid"))
                        prep.append(stage_seconds(stdout, "Preparation"))
                poses = fixed_poses(output, mol) if engine == "fixed" else vina_poses(output, mol, full_mol)
                rmsd = [rdMolAlign.CalcRMS(pose, crystal, symmetrizeConjugatedTerminalGroups=True)
                        for pose in poses[:args.modes]]
                if not rmsd:
                    raise RuntimeError(f"no output poses: {output}")
                score.update({"wall_seconds": statistics.median(times), "wall_trials": times,
                              "top1_rmsd": rmsd[0], "best_rmsd": min(rmsd), "pose_rmsd": rmsd})
                if engine == "fixed":
                    score.update({"prep_seconds": statistics.median(prep), "grid_seconds": statistics.median(grid),
                                  "search_seconds": statistics.median(search)})
                print(f"{case.entry} {engine:5} seed {seed}  {score['wall_seconds']:.4f}s  "
                      f"top1 {rmsd[0]:.3f} Å  best {min(rmsd):.3f} Å ({len(rmsd)} poses)", flush=True)
            except (RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
                score["error"] = str(error)
                print(f"{case.entry} {engine:5} seed {seed}  ERROR {error}", flush=True)
    return measurements


def stage_seconds(stdout, stage):
    match = re.search(rf"\b{stage} seconds (\d+\.\d+)", stdout)
    return float(match.group(1)) if match else math.nan


def summarize(results):
    totals = {}
    for engine in sorted({row["engine"] for row in results}):
        records = [row for row in results if row["engine"] == engine]
        measured = [row for row in records if "error" not in row]
        totals[engine] = {
            "attempts": len(records),
            "completed": len(measured),
            "top1_under_2_angstrom": sum(row["top1_rmsd"] < 2 for row in measured),
            "any_returned_pose_under_2_angstrom": sum(row["best_rmsd"] < 2 for row in measured),
            "median_wall_seconds": statistics.median(row["wall_seconds"] for row in measured) if measured else None,
        }
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, default=PROJECT / "build/fixed-dock")
    parser.add_argument("--vina", type=Path, default=PROJECT / "build-benchmark/vina")
    parser.add_argument("--engine", choices=("fixed", "vina", "both"), default="both")
    parser.add_argument("--panel", choices=("development", "holdout", "all"), default="development")
    parser.add_argument("--case", choices=[case.entry for case in CASES + HOLDOUT_CASES], nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--modes", type=int, default=9)
    parser.add_argument("--vina-exhaustiveness", type=int, default=8)
    parser.add_argument("--output", type=Path, default=PROJECT / "build-benchmark/results")
    parser.add_argument("--fixed-arg", action="append", default=[], help="Repeat as --fixed-arg=OPTION --fixed-arg=VALUE")
    args = parser.parse_args()
    if min(args.repeats, args.threads, args.modes, args.vina_exhaustiveness, *args.seeds) < 1:
        parser.error("budgets, repeats, worker count and seeds must be positive")
    engines = ("fixed", "vina") if args.engine == "both" else (args.engine,)
    panels = {"development": CASES, "holdout": HOLDOUT_CASES, "all": CASES + HOLDOUT_CASES}
    cases = panels[args.panel]
    if args.case is not None and any(entry not in {case.entry for case in cases} for entry in args.case):
        parser.error("--case selection must belong to the selected --panel")
    results = []
    for case in cases:
        if args.case is None or case.entry in args.case:
            results.extend(measure_case(args, case, engines))
    totals = summarize(results)
    report = {"method": "CCD ideal conformer; deposited heavy-atom centroid; symmetry-corrected RMSD without alignment",
              "panel": args.panel, "platform": platform.platform(),
              "binaries": {engine: executable_info(getattr(args, engine)) for engine in engines},
              "totals": totals, "results": results}
    report_path = args.output / "results.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(totals, indent=2))
    print(report_path)


if __name__ == "__main__":
    main()
