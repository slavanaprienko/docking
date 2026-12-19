"""Read prepared receptor selections and CCD topology for native typing."""

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from .._prepared import prepared
from ._native import ligand_properties, receptor_properties


ATOM_FIELDS = (
    "group_PDB", "type_symbol", "label_atom_id", "label_comp_id", "label_asym_id",
    "label_entity_id", "label_seq_id", "label_alt_id", "Cartn_x", "Cartn_y", "Cartn_z",
    "occupancy", "pdbx_PDB_model_num", "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code",
)
METALS = {"MG", "MN", "ZN", "CA", "FE", "CU", "CO", "NI", "NA", "K"}


def rows(block, prefix, fields):
    for row in block.find(prefix, list(fields)):
        yield [gemmi.cif.as_string(value) for value in row]


@dataclass(frozen=True, order=True)
class Residue:
    label_chain: str
    label_seq: str
    insertion: str
    auth_chain: str
    auth_seq: str
    residue: str
    kind: str

def _atom_table(block):
    """Use the same optional mmCIF columns as the native atom reader."""
    optional = {5, 6, 7, 11, 12, 13, 14, 15}
    table = block.find("_atom_site.", [f"?{field}" if i in optional else field
                                      for i, field in enumerate(ATOM_FIELDS)])
    if not len(table):
        raise ValueError("Missing receptor atom sites")
    return table


def first_model_sites(block):
    table = _atom_table(block)
    model = (table[0].str(12) if table[0].has(12) else "") or "1"
    sites = []
    for row in table:
        if ((row.str(12) if row.has(12) else "") or "1") != model:
            continue
        s = [row.str(i) if row.has(i) else "" for i in range(len(ATOM_FIELDS))]
        s[11], s[12], s[13] = s[11] or "1", model, s[13] or s[4]
        sites.append(s)
    return sites


def position(site):
    """Parse CIF numbers including their standard uncertainty syntax."""
    xyz = tuple(gemmi.cif.as_number(value) for value in site[8:11])
    if not np.isfinite(xyz).all():
        raise ValueError(f"Missing or invalid coordinates for atom {site[2]}")
    return xyz


def selected_sites(sites):
    """Use the native alternate occupancy precision and sorted-label tie break."""
    weights = defaultdict(lambda: np.float32(0))
    usable = []
    for site in sites:
        occupancy = np.float32(gemmi.cif.as_number(site[11], 1.))
        if occupancy <= 0:
            continue
        usable.append(site)
        if site[7]:
            weights[site[7]] += occupancy
    preferred = min(weights, key=lambda alt: (-weights[alt], alt)) if weights else ""
    seen = set()
    for site in usable:
        if site[7] in ("", preferred) and site[2] not in seen:
            seen.add(site[2])
            yield site


def _receptor_records(path, chain):
    """Match native model, chain, and alternate-site selection."""
    block = gemmi.cif.read_file(str(path)).sole_block()
    polymers = dict(rows(block, "_entity_poly.", ("entity_id", "type")))
    protein_entities = {entity for entity, kind in polymers.items() if kind.startswith("polypeptide(")}
    sites = first_model_sites(block)
    # The native parser resolves metals by author chain across all models.
    author = ({(row.str(13) if row.has(13) else "") or row.str(4) for row in _atom_table(block)
               if row.str(4) == chain and ((row.has(5) and row.str(5) in protein_entities)
                                           or (not polymers and row.str(0) == "ATOM"))}
              if chain else set())
    groups = defaultdict(list)
    for s in sites:
        protein = s[5] in protein_entities or (not polymers and s[0] == "ATOM")
        metal = s[0] == "HETATM" and s[1].upper() in METALS
        if not ((protein and (not chain or chain == s[4])) or (metal and (not chain or s[13] in author))):
            continue
        occupancy = gemmi.cif.as_number(s[11], 1.)
        s[11] = str(occupancy)
        if np.float32(occupancy) > 0:
            if protein and not (s[6] or s[14]):
                raise ValueError("protein atom has neither label_seq_id nor auth_seq_id")
            groups[s[4], s[6], s[15], (s[13], s[14]) if not s[6] else None].append(s)
    atoms = []
    for group in groups.values():
        for s in selected_sites(group):
            if s[1].upper() in ("H", "D"):
                continue
            kind = "metal" if s[1].upper() in METALS else "protein"
            atoms.append((Residue(s[4], s[6], s[15], s[13], s[14], s[3], kind), s))
    if not any(r.kind == "protein" for r, _ in atoms):
        raise ValueError("No protein atoms left after chain selection")
    return atoms


def unit(xyz):
    norms = np.linalg.norm(xyz, axis=-1, keepdims=True)
    return np.divide(xyz, norms, out=np.zeros_like(xyz), where=norms > 1e-8)


def outward(xyz, edges):
    vectors = np.zeros_like(xyz)
    if len(edges):
        i, j = edges.T
        bonds = unit(xyz[..., i, :] - xyz[..., j, :])
        np.add.at(np.moveaxis(vectors, -2, 0), i, np.moveaxis(bonds, -2, 0))
        np.add.at(np.moveaxis(vectors, -2, 0), j, -np.moveaxis(bonds, -2, 0))
    return unit(vectors)


def adjacent(left, right):
    if left.label_chain != right.label_chain or left.auth_chain != right.auth_chain:
        return False
    try:
        if left.label_seq and right.label_seq:
            return int(right.label_seq) - int(left.label_seq) == 1
        a, b = int(left.auth_seq), int(right.auth_seq)
    except ValueError:
        return False
    if a == b:
        return (right.insertion == "A" if not left.insertion else
                len(left.insertion) == len(right.insertion) == 1
                and ord(right.insertion) - ord(left.insertion) == 1)
    return b == a + 1 and not right.insertion


def receptor_bonds(xyz, tree, atom_keys, metal, residue_index):
    i, j = tree.query_pairs(1.93, output_type="ndarray").T
    real = ~(metal[i] | metal[j])
    same_residue = residue_index[i] == residue_index[j]
    edges = list(zip(i[real & same_residue], j[real & same_residue]))
    for a, b in zip(i[real & ~same_residue], j[real & ~same_residue]):
        res_a, atom_a = atom_keys[a]
        res_b, atom_b = atom_keys[b]
        if (atom_a, atom_b) == ("N", "C"):
            res_a, res_b, atom_a, atom_b = res_b, res_a, atom_b, atom_a
        if ((atom_a, atom_b) == ("C", "N") and adjacent(res_a, res_b)
                and np.linalg.norm(xyz[a] - xyz[b]) < 1.65):
            edges.append((a, b))
    return np.asarray(edges, dtype=np.intp).reshape(-1, 2)


def _receptor_columns(path, chain):
    records = _receptor_records(path, chain)
    xyz = np.array([position(atom) for _, atom in records])
    atom_keys = tuple((residue, atom[2]) for residue, atom in records)
    if len(set(atom_keys)) != len(atom_keys):
        raise ValueError("Prepared receptor contains duplicate selected atom identities")
    residue_numbers = {residue: i for i, residue in enumerate(dict.fromkeys(r for r, _ in records))}
    residue_index = np.array([residue_numbers[r] for r, _ in records], dtype=np.intp)
    names = [name for _, name in atom_keys]
    elements = [atom[1].upper() for _, atom in records]
    residues = [r.residue for r, _ in records]
    metal = np.array([r.kind == "metal" for r, _ in records])
    return xyz, atom_keys, residue_index, names, elements, residues, metal


def _receptor_rows(lib, path, chain, center):
    # Typing and bond tests use the same centered floats as the uncached path.
    data = prepared(_receptor_columns, path, chain)
    coordinates, atom_keys, residue_index, names, elements, residues, metal = data
    xyz = coordinates - center
    native = receptor_properties(lib, names, elements, residues, xyz)
    tree = cKDTree(xyz)
    native[:, 3:6] = outward(xyz, receptor_bonds(xyz, tree, atom_keys, metal, residue_index))
    return native


def _ligand_graph(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    atoms = list(rows(block, "_chem_comp_atom.", ("atom_id", "type_symbol")))
    if not atoms or len({name for name, _ in atoms}) != len(atoms):
        raise ValueError("Expected distinct CCD atom identities")
    names = tuple(name for name, element in atoms if element.upper() not in ("H", "D"))
    indices = {name: i for i, name in enumerate(names)}
    edges = [(indices[a], indices[b])
             for a, b in rows(block, "_chem_comp_bond.", ("atom_id_1", "atom_id_2"))
             if a in indices and b in indices]
    return names, np.asarray(edges, dtype=np.intp).reshape(-1, 2)


def ordered_rows(lib, receptor, ligand, names, xyz, chain=None):
    """Return typed rows, CCD-order coordinates, and the inverse atom permutation."""
    path = Path(ligand).resolve(strict=True)
    ccd_names, edges = _ligand_graph(path)
    if len(names) != len(set(names)) or set(names) != set(ccd_names):
        raise ValueError("Pose atom names must match the unique CCD heavy names")
    by_name = {name: i for i, name in enumerate(names)}
    permutation = [by_name[name] for name in ccd_names]
    ordered = np.ascontiguousarray(xyz[:, permutation, :])
    points = ordered.reshape(-1, 3)
    center = np.array([math.fsum(axis) / len(points) for axis in points.T])
    centered = ordered - center
    receptor_rows = _receptor_rows(lib, Path(receptor), chain, center)
    ligand_rows = ligand_properties(lib, path, ccd_names)
    poses = np.broadcast_to(ligand_rows, (*centered.shape[:2], 11)).copy(order="C")
    poses[..., :3] = centered
    poses[..., 3:6] = outward(centered, edges)
    return receptor_rows, poses, ordered, np.argsort(permutation)
