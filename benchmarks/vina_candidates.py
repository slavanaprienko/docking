"""Prepare AutoDock Vina poses for the Fixed Dock accuracy workflow."""

import math
import subprocess
import sys

import gemmi
from rdkit import Chem

from run import ATOM_FIELDS, Case, prepare_vina, read_ccd, rows, vina_poses


VINA_MODES = 9


def vina_search(executable, receptor, ligand, chain, center, size, seed, threads, directory):
    full, _ = read_ccd(ligand)
    block = gemmi.cif.read_file(str(receptor)).sole_block()
    sites = list(rows(block, "_atom_site.", ATOM_FIELDS))
    if not sites:
        raise ValueError("Vina preparation requires receptor atom sites")
    first_model = sites[0][12]
    sites = [site for site in sites if site[12] == first_model]
    case = Case(block.name, ligand.stem, "", receptor_chain=chain or "")
    receptor_pdbqt, ligand_pdbqt, missing = prepare_vina(case, full, sites, directory)
    if missing:
        omitted = ", ".join(f"{site} {name}" for site, name in sorted(missing.items()))
        print(f"Vina preparation omitted {omitted}", file=sys.stderr)

    output = directory / "vina.pdbqt"
    command = [executable, "--receptor", str(receptor_pdbqt), "--ligand", str(ligand_pdbqt),
               "--seed", str(seed), "--num_modes", str(VINA_MODES), "--exhaustiveness", "8",
               "--energy_range", "3", "--out", str(output)]
    if threads is not None:
        command.extend(("--cpu", str(threads)))
    for axis, coordinate, width in zip("xyz", center, size, strict=True):
        command.extend((f"--center_{axis}", coordinate, f"--size_{axis}", width))
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    return output


def add_hydrogens(pose, full):
    explicit = Chem.AddHs(pose, addCoords=True)
    positions = explicit.GetConformer().GetPositions()
    by_name = {atom.GetProp("ccd_name"): atom.GetIdx() for atom in explicit.GetAtoms()
               if atom.GetAtomicNum() != 1}
    attached = {name: iter(atom.GetIdx() for atom in explicit.GetAtomWithIdx(i).GetNeighbors()
                           if atom.GetAtomicNum() == 1) for name, i in by_name.items()}
    coordinates = {}
    for atom in full.GetAtoms():
        name = atom.GetProp("ccd_name")
        if atom.GetAtomicNum() == 1:
            neighbors = list(atom.GetNeighbors())
            if len(neighbors) != 1 or neighbors[0].GetProp("ccd_name") not in attached:
                raise ValueError(f"Cannot place CCD hydrogen {name}")
            index = next(attached[neighbors[0].GetProp("ccd_name")], None)
            if index is None:
                raise ValueError(f"No hydrogen position for CCD atom {name}")
        else:
            index = by_name[name]
        point = positions[index]
        if not all(map(math.isfinite, point)):
            raise ValueError(f"Nonfinite Vina coordinates for CCD atom {name}")
        coordinates[name] = point
    return coordinates


def merge_vina(fixed, vina, ligand):
    full, _ = read_ccd(ligand)
    remove = Chem.RemoveHsParameters()
    remove.removeDefiningBondStereo = True
    remove.removeIsotopes = True
    heavy = Chem.RemoveHs(full, remove)
    try:
        models = vina_poses(vina, heavy, full)
    except (KeyError, ValueError) as error:
        raise ValueError("Unable to map Vina poses to the CCD ligand") from error
    energies = [line.split()[3] for line in vina.read_text().splitlines()
                if line.startswith("REMARK VINA RESULT:")]
    if not models or len(models) != len(energies) or not all(math.isfinite(float(s)) for s in energies):
        raise ValueError("Expected Vina poses with finite scores")

    document = gemmi.cif.read_file(str(fixed))
    block = document.sole_block()
    poses = block.get_mmcif_category("_fixed_dock_pose.", raw=True)
    atoms = block.get_mmcif_category("_atom_site.", raw=True)
    template = [i for i, model in enumerate(atoms["pdbx_PDB_model_num"]) if model == "1"]
    names = [gemmi.cif.as_string(atoms["label_atom_id"][i]) for i in template]
    if not names or len(names) != len(set(names)) or set(names) != {
            atom.GetProp("ccd_name") for atom in full.GetAtoms()}:
        raise ValueError("Fixed Dock and Vina atom identities differ")
    poses["native_rank"] = poses["model_id"].copy()
    poses["engine"] = ["fixed-dock"] * len(poses["model_id"])
    for rank, (pose, score) in enumerate(zip(models, energies, strict=True), 1):
        model_id = str(len(poses["model_id"]) + 1)
        for field, value in (("model_id", model_id), ("score", score),
                             ("native_rank", str(rank)), ("engine", "vina")):
            poses[field].append(value)
        coords = add_hydrogens(pose, full)
        for i, name in zip(template, names, strict=True):
            row = {field: values[i] for field, values in atoms.items()}
            row.update(pdbx_PDB_model_num=model_id, id=str(len(atoms["id"]) + 1))
            for axis, value in zip("xyz", coords[name], strict=True):
                row[f"Cartn_{axis}"] = f"{value:.4f}"
            for field, value in row.items():
                atoms[field].append(value)
    block.set_mmcif_category("_fixed_dock_pose.", poses, raw=True)
    block.set_mmcif_category("_atom_site.", atoms, raw=True)
    return document
