"""Convert common structure and library formats to native docking inputs."""

from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import math
from pathlib import Path

import gemmi
from rdkit import Chem

from benchmarks.ligand_preparation import ORDERS, _preserves_stereo, prepare, write_ccd
from benchmarks.run import read_ccd_block


def suffix(path):
    return (path.with_suffix("") if path.suffix.lower() == ".gz" else path).suffix.lower()


@contextmanager
def open_input(path, mode):
    opener = gzip.open if path.suffix.lower() == ".gz" else Path.open
    with opener(path, mode, **({"encoding": "utf-8-sig"} if mode == "rt" else {})) as stream:
        yield stream


def receptor_input(source, work, chain):
    kind = suffix(source)
    if kind in (".pdb", ".ent"):
        structure = gemmi.read_structure(str(source), format=gemmi.CoorFormat.Pdb)
        structure.setup_entities()
        structure.assign_label_seq_id(force=True)
        document = structure.make_mmcif_document()
        path = work / "receptor.cif"
        document.write_file(str(path))
    elif kind in (".cif", ".mmcif"):
        document = gemmi.cif.read(str(source))
        path = source
        if source.suffix.lower() == ".gz":
            path = work / "receptor.cif"
            document.write_file(str(path))
    else:
        raise ValueError(f"Unsupported receptor format {kind!r}. Use PDB or mmCIF.")

    block = document.sole_block()
    protein = {row.str(0) for row in block.find("_entity_poly.", ("entity_id", "type"))
               if row.str(1).startswith("polypeptide(")}
    rows = block.find("_atom_site.", ("group_PDB", "label_entity_id", "label_asym_id",
                                      "auth_asym_id", "pdbx_PDB_model_num"))
    if not len(rows):
        raise ValueError("The receptor has no mmCIF atom sites.")
    model = rows[0].str(4)
    polymer_table = bool(len(block.find("_entity_poly.", ("entity_id", "type"))))
    chains = {(row.str(2), row.str(3)) for row in rows if row.str(4) == model
              and (row.str(1) in protein or (not polymer_table and row.str(0) == "ATOM"))}
    if not chains:
        raise ValueError("The receptor has no protein chains in its first model.")
    if chain is None:
        return path, None
    if kind not in (".pdb", ".ent") and any(label == chain for label, _ in chains):
        return path, chain
    matches = {label for label, author in chains if author == chain}
    if len(matches) == 1:
        return path, matches.pop()
    options = ", ".join(f"{label} (author {author})" for label, author in sorted(chains))
    raise ValueError(f"Chain {chain!r} must resolve to one protein label chain. Available: {options}.")


@dataclass
class Record:
    name: str
    payload: object
    error: str = ""


def ligand_records(path):
    kind = suffix(path)
    if kind in (".smi", ".smiles"):
        with open_input(path, "rt") as stream:
            first = True
            for line in stream:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                columns = line.split(maxsplit=1)
                if first and columns[0].lower() == "smiles":
                    first = False
                    continue
                first = False
                yield Record(columns[1] if len(columns) == 2 else "", columns[0])
    elif kind in (".sdf", ".sd"):
        with open_input(path, "rb") as stream:
            for mol in Chem.ForwardSDMolSupplier(stream, removeHs=False):
                if mol is None:
                    yield Record("", None, "RDKit could not parse this SDF record.")
                else:
                    yield Record(mol.GetProp("_Name") if mol.HasProp("_Name") else "", mol)
    elif kind in (".mol", ".mol2"):
        with open_input(path, "rt") as stream:
            text = stream.read()
        if kind == ".mol2" and text.count("@<TRIPOS>MOLECULE") != 1:
            raise ValueError("Use one molecule per MOL2 file or supply a multi-record SDF.")
        parser = Chem.MolFromMol2Block if kind == ".mol2" else Chem.MolFromMolBlock
        mol = parser(text, removeHs=False)
        if mol is None:
            yield Record("", None, f"RDKit could not parse this {kind[1:].upper()} molecule.")
        else:
            yield Record(mol.GetProp("_Name") if mol.HasProp("_Name") else "", mol)
    elif kind in (".cif", ".mmcif"):
        for block in gemmi.cif.read(str(path)):
            yield Record(block.name, block)
    else:
        raise ValueError(f"Unsupported ligand format {kind!r}. Use SMILES, SDF, MOL, MOL2, or CCD CIF.")


def validate_molecule(mol):
    if len(Chem.GetMolFrags(mol)) != 1 or mol.GetNumHeavyAtoms() < 2:
        raise ValueError("Use a connected ligand with at least two heavy atoms.")
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        raise ValueError("The ligand contains a radical.")
    if any(bond.GetBondType() not in ORDERS for bond in mol.GetBonds()):
        raise ValueError("The ligand contains an unsupported bond type.")


def prepare_record(record, directory, index, regenerate):
    payload = record.payload
    if isinstance(payload, gemmi.cif.Block):
        document = gemmi.cif.Document()
        block = document.add_copied_block(payload)
        atoms = block.find_loop("_chem_comp_atom.atom_id")
        if not len(atoms):
            raise ValueError("Use a CCD ligand CIF with ideal coordinates and bond orders.")
        if not len(block.find_loop("_chem_comp_atom.charge")):
            atoms.get_loop().add_columns(["_chem_comp_atom.charge"], "0")
        mol, _ = read_ccd_block(block, payload.name)
        validate_molecule(mol)
        if not regenerate:
            block.name = f"candidate_{index}"
            path = directory / f"{block.name}.cif"
            document.write_file(str(path))
            return path, "ccd"
        payload = mol

    if isinstance(payload, Chem.Mol):
        validate_molecule(payload)
        if not regenerate and payload.GetNumConformers() and payload.GetConformer().Is3D():
            mol = Chem.AddHs(payload, addCoords=True)
            conf = mol.GetConformer()
            if any(not math.isfinite(axis) for xyz in conf.GetPositions() for axis in xyz):
                raise ValueError("The ligand contains nonfinite 3D coordinates.")
            if any((conf.GetAtomPosition(b.GetBeginAtomIdx()) -
                    conf.GetAtomPosition(b.GetEndAtomIdx())).Length() < 0.25
                   for b in mol.GetBonds()):
                raise ValueError("A 3D bond is shorter than 0.25 Å. Use --regenerate-3d to embed the ligand.")
            if not _preserves_stereo(mol):
                raise ValueError("3D coordinates disagree with stereochemistry. Use --regenerate-3d.")
            return write_ccd(mol, directory, index), "supplied-3d"
        payload = Chem.MolToSmiles(Chem.RemoveHs(payload), isomericSmiles=True)

    path, error = prepare((index, payload, directory))
    if path is None:
        raise ValueError(error)
    return path, "embedded"
