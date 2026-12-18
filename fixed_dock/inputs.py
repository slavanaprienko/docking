"""Convert common structure and library formats to native docking inputs."""

from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import math
from pathlib import Path
import shutil

import gemmi
from rdkit import Chem

from benchmarks.ligand_preparation import ORDERS, _preserves_stereo, prepare, write_ccd
from benchmarks.run import read_ccd_block


# Keep the frontend's per-record validation in sync with src/chemistry.cpp.
LIGAND_ELEMENTS = frozenset("H C N O S P F Cl Br I Si B Se Mg Mn Zn Ca Fe Cu Co Ni Na K".split())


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
    rows = block.find("_atom_site.", ("group_PDB", "?label_entity_id", "label_asym_id",
                                      "?auth_asym_id", "?pdbx_PDB_model_num"))
    if not len(rows):
        raise ValueError("The receptor has no mmCIF atom sites.")
    model = (rows[0].str(4) if rows[0].has(4) else "") or "1"
    polymer_table = bool(len(block.find("_entity_poly.", ("entity_id", "type"))))
    chains = {(row.str(2), (row.str(3) if row.has(3) else "") or row.str(2)) for row in rows
              if ((row.str(4) if row.has(4) else "") or "1") == model
              and ((row.has(1) and row.str(1) in protein) or (not polymer_table and row.str(0) == "ATOM"))}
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


def library(files, smiles):
    for path in files:
        count = 0
        try:
            for count, record in enumerate(ligand_records(path), 1):
                yield str(path), count, record
            if count == 0:
                yield str(path), 1, Record("", None, "The ligand file has no records.")
        except (OSError, RuntimeError, ValueError) as error:
            yield str(path), count + 1, Record("", None, str(error))
    for index, text in enumerate(smiles, 1):
        yield "--smiles", index, Record(f"smiles-{index}", text)


def validate_molecule(mol):
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in LIGAND_ELEMENTS:
            raise ValueError(f"Unsupported ligand element {atom.GetSymbol()}")
        if atom.GetIsotope() and (atom.GetAtomicNum(), atom.GetIsotope()) != (1, 2):
            raise ValueError("CCD conversion cannot preserve this isotope label. Only deuterium is supported.")
    if len(Chem.GetMolFrags(mol)) != 1 or mol.GetNumHeavyAtoms() < 2:
        raise ValueError("Use a connected ligand with at least two heavy atoms.")
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        raise ValueError("The ligand contains a radical.")
    if any(bond.GetBondType() not in ORDERS for bond in mol.GetBonds()):
        raise ValueError("The ligand contains an unsupported bond type.")


PROTONATION_TAG = "_fixed_dock_ligand.protonation"


def normalize_ideal_coordinates(block, count):
    """Remove optional CIF uncertainties before RDKit reads the coordinate columns."""
    for axis in "xyz":
        column = block.find_loop(f"_chem_comp_atom.pdbx_model_Cartn_{axis}_ideal")
        if len(column) != count:
            raise ValueError("A CCD ligand needs three ideal coordinates per atom")
        for i, raw in enumerate(column):
            text = gemmi.cif.as_string(raw)
            number = gemmi.cif.as_number(text)
            if not math.isfinite(number):
                raise ValueError(f"Invalid CCD ideal {axis} coordinate on atom {i + 1}")
            if "(" in text or text != raw:
                column[i] = repr(number)


def supplied_protonation(record):
    if not isinstance(record.payload, gemmi.cif.Block):
        return False
    values = list(record.payload.find_values(PROTONATION_TAG))
    if values and (len(values) != 1 or gemmi.cif.as_string(values[0]) != "supplied"):
        raise ValueError(f"Invalid {PROTONATION_TAG} tag")
    return bool(values)


def prepare_record(record, directory, index, regenerate, protonation="auto"):
    tagged = supplied_protonation(record)
    supplied = protonation == "supplied" or (protonation == "auto" and tagged)
    path, mode = _prepare_record(record, directory, index, regenerate, supplied)
    if supplied and (not tagged or regenerate):
        document = gemmi.cif.read_file(str(path))
        document.sole_block().set_pair(PROTONATION_TAG, "supplied")
        document.write_file(str(path))
    elif tagged and not supplied and not regenerate:
        document = gemmi.cif.read_file(str(path))
        document.sole_block().find_values(PROTONATION_TAG).erase()
        document.write_file(str(path))
    return path, mode


def _prepare_record(record, directory, index, regenerate, supplied):
    payload = record.payload
    if isinstance(payload, str):
        # A failure in the native CIF reader would otherwise stop the entire batch.
        molecule = Chem.MolFromSmiles(payload)
        if molecule is None:
            raise ValueError("RDKit could not parse the SMILES")
        validate_molecule(molecule)
    if isinstance(payload, gemmi.cif.Block):
        document = gemmi.cif.Document()
        block = document.add_copied_block(payload)
        atoms = block.find_loop("_chem_comp_atom.atom_id")
        if not len(atoms):
            raise ValueError("Use a CCD ligand CIF with ideal coordinates and bond orders.")
        names = [gemmi.cif.as_string(value) for value in atoms]
        if not all(names) or len(set(names)) != len(names):
            raise ValueError("Every CCD atom needs a distinct name")
        normalize_ideal_coordinates(block, len(atoms))
        charges = block.find_loop("_chem_comp_atom.charge")
        if supplied and (len(charges) != len(atoms) or any(gemmi.cif.is_null(q) for q in charges)):
            raise ValueError("Supplied protonation requires the formal charge of every CCD atom")
        if not len(charges):
            atoms.get_loop().add_columns(["_chem_comp_atom.charge"], "0")
        mol, _ = read_ccd_block(block, payload.name)
        validate_molecule(mol)
        if supplied:
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() in (7, 8, 16, 34) and atom.GetTotalNumHs():
                    raise ValueError("Supplied CCD protonation needs explicit bonded hydrogens "
                                     f"on atom {atom.GetProp('ccd_name')}")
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


def prepare_library(args, work):
    """Retain a row for each requested ligand, including parse and preparation errors."""
    rows, prepared = [], []
    tagged = False
    for index, (filename, ordinal, record) in enumerate(library(args.ligand, args.smiles), 1):
        row = dict(index=index, id=record.name or f"ligand-{index}", source=filename,
                   record=ordinal, status="preparation_failed", preparation="", score="",
                   heavy_atoms="", poses="", pose_file="", error=record.error)
        rows.append(row)
        if record.error:
            continue
        try:
            path, method = prepare_record(record, work, index, args.regenerate_3d, args.ligand_protonation)
            tagged |= supplied_protonation(record)
        except (RuntimeError, ValueError, KeyError) as error:
            row["error"] = str(error)
        else:
            row.update(status="not_scored", preparation=method)
            prepared.append((path, row))
    return rows, prepared, tagged


def save_inputs(out, receptor, prepared):
    inputs = out / "prepared"
    inputs.mkdir()
    shutil.copyfile(receptor, inputs / "receptor.cif")
    with (inputs / "library.cif").open("wb") as library_cif:
        for path, _ in prepared:
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, library_cif)
            library_cif.write(b"\n")


def heavy_graph(mol):
    options = Chem.RemoveHsParameters()
    # RDKit otherwise retains hydrogens that specify imine geometry.
    options.removeDefiningBondStereo = True
    options.removeIsotopes = True
    heavy = Chem.RemoveHs(mol, options)
    if heavy.GetNumAtoms() != mol.GetNumHeavyAtoms():
        raise ValueError("Could not match heavy-atom coordinates to the ligand graph")
    return heavy
