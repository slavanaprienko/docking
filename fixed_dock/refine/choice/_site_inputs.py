"""Read receptor geometry and the ligand's graph without reading CCD coordinates."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski
from scipy.spatial import cKDTree

from ._site_geometry import (
    bond_axes, enclosure, hbond_range, max_at, oriented_factors, ramp, ring_geometry, unit,
)

CHEMISTRY_NAMES = (
    "atomic_number", "formal_charge", "vdw_radius_A", "heavy_degree", "heavy_bond_order_sum",
    "attached_h_count", "aromatic", "in_ring", "hybrid_sp", "hybrid_sp2", "hybrid_sp3",
    "ligand_donor", "ligand_acceptor", "ligand_hydrophobic", "aromatic_nitrogen",
    "aromatic_n_acceptor", "aromatic_n_donor", "element_carbon", "element_nitrogen",
    "element_oxygen", "element_sulfur", "element_phosphorus", "element_halogen",
    "smallest_ring_size", "covalent_hetero_fraction",
)
RECEPTOR_CLASSES = (
    "all", "backbone_donor", "backbone_acceptor", "sidechain_donor", "sidechain_acceptor",
    "positive", "negative", "hydrophobic", "aromatic_carbon", "aromatic_hetero",
    "metal", "sulfur",
)
RESIDUES = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS",
    "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "OTHER",
)
BOND_ORDER = {
    "SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE,
    "AROM": Chem.BondType.AROMATIC, "DELO": Chem.BondType.AROMATIC,
}
METALS = {"MG", "MN", "ZN", "CA", "FE", "CU", "CO", "NI", "NA", "K"}
HIS = {"HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
RING_ATOMS = {
    "HIS": (("CG", "ND1", "CE1", "NE2", "CD2"),),
    "PHE": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
    "TRP": (("CG", "CD1", "NE1", "CE2", "CD2"), ("CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3")),
    "TYR": (("CG", "CD1", "CE1", "CZ", "CE2", "CD2"),),
}
ATOM_FIELDS = (
    "group_PDB", "type_symbol", "label_atom_id", "label_comp_id", "label_asym_id",
    "label_entity_id", "label_seq_id", "label_alt_id", "Cartn_x", "Cartn_y", "Cartn_z",
    "occupancy", "pdbx_PDB_model_num", "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code",
)
PERIODIC = Chem.GetPeriodicTable()


@dataclass
class Ligand:
    atom_names: tuple
    hydrogen_names: tuple
    hydrogen_owner: np.ndarray
    edges: np.ndarray
    rings: tuple
    description: np.ndarray
    classes: tuple
    donor: np.ndarray
    acceptor: np.ndarray
    hydrophobic: np.ndarray
    lone_pair: np.ndarray
    exclude_local: np.ndarray

    @classmethod
    def from_ccd(cls, path):
        block = gemmi.cif.read(str(path)).sole_block()
        heavy, hydrogen = {}, {}
        builder = Chem.RWMol()
        for row in block.find("_chem_comp_atom.", ["atom_id", "type_symbol", "?charge"]):
            name, element = row.str(0), row.str(1).upper()
            if name in heavy or name in hydrogen:
                raise ValueError(f"Duplicate CCD atom name {name}")
            if element in ("H", "D", "T"):
                hydrogen[name] = -1
                continue
            atom = Chem.Atom(element.capitalize())
            atom.SetFormalCharge(int(row.str(2) or 0) if row.has(2) else 0)
            heavy[name] = builder.AddAtom(atom)
        if not heavy:
            raise ValueError("Ligand CCD has no heavy atoms")
        for row in block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order"]):
            a, b, order = (row.str(i) for i in range(3))
            if a in heavy and b in heavy:
                if order not in BOND_ORDER:
                    raise ValueError(f"Unsupported ligand CCD bond order {order}")
                builder.AddBond(heavy[a], heavy[b], BOND_ORDER[order])
            if a in hydrogen and b in heavy:
                hydrogen[a] = heavy[b]
            if b in hydrogen and a in heavy:
                hydrogen[b] = heavy[a]
        # Hydrogen counts come from CCD bonds when explicit hydrogen rows are present.
        # Use RDKit implicit valence otherwise, as with a heavy-only CCD.
        owners = np.array(list(hydrogen.values()), dtype=np.intp)
        known = owners[owners >= 0]
        if len(owners) and len(known) != len(owners):
            raise ValueError("CCD hydrogen lacks a heavy-atom bond")
        h_counts = np.bincount(known, minlength=len(heavy))
        for atom, count in zip(builder.GetAtoms(), h_counts, strict=True):
            if count:
                atom.SetNumExplicitHs(int(count))
        mol = builder.GetMol()
        Chem.SanitizeMol(mol)
        donor = np.zeros(len(heavy), bool)
        acceptor = np.zeros_like(donor)
        for name, roles in ((Lipinski._HDonors, donor), (Lipinski._HAcceptors, acceptor)):
            for (index,) in name(mol):
                roles[index] = True
        rings = tuple(np.asarray(ring, dtype=np.intp) for ring in mol.GetRingInfo().AtomRings()
                      if len(ring) in (5, 6, 7) and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring))
        all_rings = mol.GetRingInfo().AtomRings()
        edges = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()],
                         dtype=np.intp).reshape(-1, 2)
        excluded = np.eye(len(heavy), dtype=bool)
        excluded[edges[:, 0], edges[:, 1]] = True
        excluded[edges[:, 1], edges[:, 0]] = True
        types, features, hydrophobes, lone_pair = [], [], [], []
        for i, a in enumerate(mol.GetAtoms()):
            number = a.GetAtomicNum()
            aro = a.GetIsAromatic()
            charge = a.GetFormalCharge()
            azote = aro and number == 7
            degree = a.GetDegree()
            hydro = (number in (6, 9, 16, 17, 35, 53) and charge == 0
                     and (aro or all(n.GetAtomicNum() not in (7, 8, 15) for n in a.GetNeighbors())))
            kind = ("aromatic_N_acceptor" if azote and acceptor[i] else
                    "aromatic_N_donor" if azote and donor[i] else
                    "aromatic_N_other" if azote else "positive" if charge > 0 else
                    "negative" if charge < 0 else "donor_acceptor" if donor[i] and acceptor[i] else
                    "donor" if donor[i] else "acceptor" if acceptor[i] else
                    "aromatic_carbon" if aro and number == 6 else "hydrophobic" if hydro else "other")
            types.append(kind)
            hydrophobes.append(hydro)
            lone_pair.append(2 if aro else 1 if number in (8, 16) and degree == 1 else 0)
            features.append((
                number, charge, PERIODIC.GetRvdw(number), degree,
                sum(b.GetBondTypeAsDouble() for b in a.GetBonds()), a.GetTotalNumHs(), aro, a.IsInRing(),
                a.GetHybridization() == Chem.HybridizationType.SP, a.GetHybridization() == Chem.HybridizationType.SP2,
                a.GetHybridization() == Chem.HybridizationType.SP3, donor[i], acceptor[i], hydro,
                azote, azote and acceptor[i], azote and donor[i], number == 6, number == 7, number == 8,
                number == 16, number == 15, number in (9, 17, 35, 53),
                min((len(ring) for ring in all_rings if i in ring), default=0),
                sum(n.GetAtomicNum() != 6 for n in a.GetNeighbors()) / max(degree, 1),
            ))
        return cls(tuple(heavy), tuple(hydrogen), owners, edges, rings, np.asarray(features, np.float32),
                   tuple(types), donor, acceptor, np.array(hydrophobes), np.array(lone_pair), excluded)

    def h_axes(self, xyz, hydrogen):
        directions = np.zeros((*xyz.shape[:2], 3, 3), dtype=float)
        if hydrogen is not None and len(self.hydrogen_owner):
            counts = defaultdict(int)
            for i, owner in enumerate(self.hydrogen_owner):
                slot = counts[owner]
                if slot < directions.shape[-2]:
                    directions[:, owner, slot] = unit(hydrogen[:, i] - xyz[:, owner])
                    counts[owner] += 1
        return directions


def family(code):
    return "HIS" if code in HIS else code


def protein_roles(code, name, state, protonated):
    if code == "HIS" and name in ("ND1", "NE2"):
        if state in ("HIP", "HSP"):
            return True, False, .5
        if state in ("HID", "HSD", "HIE", "HSE"):
            donor = (name == "ND1") == (state in ("HID", "HSD"))
            return donor, not donor, 0.
        if protonated is not None:
            return bool(protonated), not protonated, 0.
        return True, True, 0.
    if name == "N":
        return code != "PRO" or bool(protonated), False, 0.
    if name in ("OG", "OG1", "OH", "SG"):
        return True, True, 0.
    if name in ("O", "OXT", "OD1", "OE1", "OD2", "OE2"):
        q = -.5 if code in ("ASP", "GLU") and name not in ("O", "OXT") else 0.
        return False, True, q
    if name in ("NZ", "NH1", "NH2", "NE", "ND2", "NE2", "NE1"):
        q = (1. if code == "LYS" else 1 / 3 if code == "ARG" else 0.)
        return True, False, q
    return False, name == "SD" and code == "MET", 0.


def select_altloc(records):
    sums = defaultdict(float)
    for atom in records:
        if atom[0]:
            sums[atom[0]] += atom[1]
    best = min(sums, key=lambda alt: (-sums[alt], alt)) if sums else ""
    selected = {}
    for atom in records:
        alt, occupancy, name, *_ = atom
        if alt not in ("", best):
            continue
        prior = selected.get(name)
        if prior is None or occupancy > prior[1]:
            selected[name] = atom
    return selected


@dataclass
class Receptor:
    xyz: np.ndarray
    tree: cKDTree
    axes: np.ndarray
    degree: np.ndarray
    normal: np.ndarray
    hydrogen: np.ndarray
    lone_pair: np.ndarray
    radius: np.ndarray
    charge: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    backbone: np.ndarray
    metal: np.ndarray
    hydrophobic: np.ndarray
    types: np.ndarray
    residue: np.ndarray
    residue_index: np.ndarray
    ring_center: np.ndarray
    ring_normal: np.ndarray
    h_donor: np.ndarray
    h_acceptor: np.ndarray
    burial: np.ndarray

    @classmethod
    def from_cif(cls, path, chain=None):
        block = gemmi.cif.read(str(path)).sole_block()
        optional_fields = {6, 7, 11, 12, 13, 14, 15}
        table = block.find("_atom_site.", [("?" if i in optional_fields else "") + field
                                          for i, field in enumerate(ATOM_FIELDS)])
        if not len(table):
            raise ValueError("Receptor lacks the required atom_site columns")
        entity = {row.str(0) for row in block.find("_entity_poly.", ["entity_id", "type"])
                  if row.str(1).startswith("polypeptide(")}
        first_model = table[0].str(12) if table[0].has(12) else ""
        groups = defaultdict(list)
        metal_rows = []
        hist = {}
        for row in block.find("_fixed_dock_histidine.",
                              ["model", "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code", "state"]):
            if row.str(0) == first_model:
                hist[row.str(1), row.str(2), row.str(3)] = row.str(4)
        selected_authors = {row.str(13) for row in table if row.str(4) == chain and row.has(13)}
        for row in table:
            if (row.str(12) if row.has(12) else "") != first_model:
                continue
            record, element, label = row.str(0), row.str(1).upper(), row.str(4)
            author = row.str(13) if row.has(13) else label
            polymer = record == "ATOM" and (not entity or row.str(5) in entity)
            metal = record == "HETATM" and element in METALS and row.str(2).upper() == element
            if chain is not None and label != chain and not (metal and author in selected_authors):
                continue
            if not polymer and not metal:
                continue
            occupancy = float(row.str(11)) if row.has(11) and row.str(11) else 1.
            if occupancy <= 0:
                continue
            coords = tuple(float(row.str(i)) for i in (8, 9, 10))
            alt = row.str(7) if row.has(7) else ""
            name, code = row.str(2), row.str(3).upper()
            seq = (row.str(6) if row.has(6) else "") or (row.str(14) if row.has(14) else "")
            ins = row.str(15) if row.has(15) else ""
            key = label, seq, ins, code
            item = (alt, occupancy, name, element, coords)
            if metal:
                metal_rows.append((key, item, author))
            else:
                groups[key].append(item)
        if not groups:
            raise ValueError("No protein atoms on the requested receptor chain")
        return cls.from_groups(groups, metal_rows, hist)

    @classmethod
    def from_groups(cls, groups, metal_rows=(), hist=None):
        heavy, h_map, residue_ids, names, elements, res_codes, h_states = [], [], [], [], [], [], []
        local, chain_index, chain_order, metal_selected = [], [], defaultdict(int), defaultdict(list)
        hist = hist or {}
        for key, row, author in metal_rows:
            metal_selected[(key, author)].append(row)
        for (key, _), variants in metal_selected.items():
            groups.setdefault(key, []).extend(variants)
        ring_indices = []
        for residue_id, ((chain, seq, ins, code), variants) in enumerate(groups.items()):
            selected = select_altloc(variants)
            residue_atoms = {}
            for name, (_, _, _, element, point) in selected.items():
                if element in ("H", "D", "T"):
                    continue
                residue_atoms[name] = len(heavy)
                heavy.append(point)
                names.append(name)
                elements.append(element)
                residue_ids.append(residue_id)
                res_codes.append(family(code))
                h_states.append(hist.get((chain, seq, ins), code))
                chain_index.append(chain)
                local.append(chain_order[chain])
                h_map.append([])
            chain_order[chain] += 1
            if not residue_atoms:
                continue
            target = np.asarray([heavy[j] for j in residue_atoms.values()])
            for _, _, _, element, point in selected.values():
                if element in ("H", "D", "T"):
                    d = np.linalg.norm(target - point, axis=1)
                    if d.min() <= 1.36:
                        nearest = list(residue_atoms.values())[int(d.argmin())]
                        h_map[nearest].append(point)
            for ring in RING_ATOMS.get(family(code), ()):
                if set(ring) <= residue_atoms.keys():
                    ring_indices.append(np.array([residue_atoms[a] for a in ring]))
        xyz = np.asarray(heavy, dtype=float)
        n = len(xyz)
        tree = cKDTree(xyz)
        name, element, code = map(np.asarray, (names, elements, res_codes))
        backbone = np.isin(name, sorted(BACKBONE)) & np.isin(code, RESIDUES[:-1])
        resid = np.asarray(residue_ids)
        chain_index, local = np.asarray(chain_index), np.asarray(local)
        metal = np.isin(element, sorted(METALS))
        hydrophobic = np.isin(element, ("C", "S")) & ~backbone
        u, v = tree.query_pairs(1.96, output_type="ndarray").T
        protein = ~metal[u] & ~metal[v]
        peptide = (((name[u] == "C") & (name[v] == "N"))
                   | ((name[u] == "N") & (name[v] == "C"))) & (chain_index[u] == chain_index[v])
        peptide &= (abs(local[u] - local[v]) == 1) & (np.linalg.norm(xyz[u] - xyz[v], axis=1) < 1.65)
        peptide_pairs = np.column_stack((resid[u[peptide & protein]], resid[v[peptide & protein]]))
        valid = protein & ((resid[u] == resid[v]) | peptide)
        u, v = u[valid], v[valid]
        edges = np.column_stack((u, v))
        axis, degree, _ = bond_axes(xyz[None], edges)
        axis = axis[0]
        hydrophobic[u[np.isin(element[v], ("N", "O", "P"))]] = False
        hydrophobic[v[np.isin(element[u], ("N", "O", "P"))]] = False
        hydrogen = np.zeros((n, 3, 3))
        attached = np.array([bool(h) for h in h_map])
        with_his_h = {i for i in resid[(code == "HIS") & np.isin(name, ("ND1", "NE2")) & attached]}
        for i in np.flatnonzero(attached):
            selected = np.asarray(h_map[i][:3])
            hydrogen[i, :len(selected)] = unit(selected - xyz[i])
        chemistry = [protein_roles(c, a, state, h if res in with_his_h or h else None)
                     if not is_metal else (False, False, 0.)
                     for c, a, state, h, res, is_metal in zip(code, name, h_states, attached, resid, metal)]
        donor, acceptor, charge = np.array(chemistry).T
        donor, acceptor = donor.astype(bool), acceptor.astype(bool)
        aromatic = np.array([any(a in ring for ring in RING_ATOMS.get(c, ())) for c, a in zip(code, name)])
        lone_pair = np.where(aromatic, 2, np.where(np.isin(element, ("O", "S")) & (degree == 1), 1, 0))
        centers, normals, normals_at = ring_geometry(xyz[None], tuple(ring_indices))
        normal = normals_at[0]
        rd = np.array([PERIODIC.GetRvdw(s.capitalize()) for s in element])
        rec_class = np.column_stack((
            np.ones(n, bool), donor & backbone, acceptor & backbone, donor & ~backbone, acceptor & ~backbone,
            charge > 0, charge < 0, hydrophobic, aromatic & (element == "C"), aromatic & (element != "C"),
            metal, element == "S",
        ))
        res_identity = np.array([RESIDUES.index(c) if c in RESIDUES else len(RESIDUES) - 1 for c in code])
        h_donor, h_acceptor, burial = receptor_competition(
            tree, xyz, resid, peptide_pairs, edges, donor, acceptor, backbone,
            metal, axis, degree, lone_pair, normal, hydrogen,
        )
        return cls(xyz, tree, axis, degree, normal, hydrogen, lone_pair, rd, charge, donor,
                   acceptor, backbone, metal, hydrophobic, rec_class, res_identity, resid,
                   centers[0], normals[0], h_donor, h_acceptor, burial)


def receptor_competition(tree, xyz, resid, peptide_pairs, edges, donor, acceptor, backbone,
                         metal, axis, degree, lone_pair, normal, hydrogen):
    """Role-specific protein H-bond satisfaction and receptor-side burial."""
    n = len(xyz)
    first, second = tree.query_pairs(5.6, output_type="ndarray").T
    inter = (resid[first] != resid[second]) & ~metal[first] & ~metal[second]
    u, v = first[inter], second[inter]
    diff = xyz[v] - xyz[u]
    distance = np.linalg.norm(diff, axis=1)
    direction = unit(diff)
    shell = ramp(distance, 5.6, 3.3)
    _, _, buried = enclosure(np.concatenate((direction, -direction)), np.tile(shell, 2),
                             np.r_[u, v], n)
    p = np.sort(peptide_pairs, axis=1)
    peptide_id = p[:, 0] * n + p[:, 1]
    adjacent = np.isin(np.minimum(resid[u], resid[v]) * n + np.maximum(resid[u], resid[v]), peptide_id)
    valid = ~(adjacent & backbone[u] & backbone[v])
    eligible = (donor[u] & acceptor[v]) | (acceptor[u] & donor[v])
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    close = {min(a, b) * n + max(a, b) for a, bonded in enumerate(adj)
             for k in bonded for b in adj[k] | {k} if b != a}
    covalently_near = np.isin(u * n + v, np.fromiter(close, dtype=np.int64))
    take = valid & eligible & (distance < 4.05) & ~covalently_near
    u, v, r, dx = u[take], v[take], distance[take], direction[take]
    du, au = oriented_factors(dx, axis[u], degree[u], lone_pair[u], normal[u], hydrogen[u])
    dv, av = oriented_factors(-dx, axis[v], degree[v], lone_pair[v], normal[v], hydrogen[v])
    gu = hbond_range(r) * du * av * donor[u] * acceptor[v]
    gv = hbond_range(r) * dv * au * donor[v] * acceptor[u]
    h_donor = max_at(np.r_[gu, gv], np.r_[u, v], n)
    h_acceptor = max_at(np.r_[gv, gu], np.r_[u, v], n)
    return h_donor, h_acceptor, buried
