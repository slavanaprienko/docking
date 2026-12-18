"""Local structure inventory and residue interaction checks for pocket campaigns."""

from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures

from run import ATOM_FIELDS, METALS, alternate_sites, rows


HIS = {"HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP"}
WATER = {"HOH", "DOD", "WAT"}


def residue(site):
    code = "HIS" if site[3] in HIS else site[3]
    return ":".join((site[13], site[14] + site[15], code))


def coordinates(sites):
    return np.array([list(map(float, site[8:11])) for site in sites], dtype=float).reshape(-1, 3)


@dataclass
class Structure:
    protein: list
    hetero: list
    alternatives: dict
    histidines: dict

    @classmethod
    def read(cls, path, chain):
        block = gemmi.cif.read_file(str(path)).sole_block()
        polymers = {entity for entity, kind in rows(block, "_entity_poly.", ("entity_id", "type"))
                    if kind.startswith("polypeptide(")}
        sites = list(rows(block, "_atom_site.", ATOM_FIELDS))
        if not sites:
            raise ValueError(f"No coordinate records in {path}")
        model = sites[0][12]
        groups = defaultdict(list)
        for site in sites:
            if site[12] == model:
                groups[site[4], site[14], site[15]].append(site)
        annotations = {}
        for m, label, seq, ins, state in rows(block, "_fixed_dock_histidine.",
                                             ("model", "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code", "state")):
            if m == model and (not chain or chain == label):
                annotations[label, seq, ins] = state
        protein, hetero, alternatives = [], [], {}
        for group in groups.values():
            first = group[0]
            is_protein = first[5] in polymers or (not polymers and first[0] == "ATOM")
            if is_protein and chain and first[4] != chain:
                continue
            selected = [x for x in alternate_sites(group) if x[1].upper() not in ("H", "D")]
            alt = sorted({x[7] for x in group if x[7]})
            if alt and is_protein:
                alternatives[residue(first)] = alt
            (protein if is_protein else hetero).extend(selected)
        if not protein:
            raise ValueError(f"No selected protein atoms in {path}")
        histidines = {residue(x): annotations.get((x[4], x[6], x[15]), x[3])
                      for x in protein if x[3] in HIS}
        return cls(protein, hetero, alternatives, histidines)

    def trace(self, chain):
        available = {site[4] for site in self.protein}
        if not chain and len(available) != 1:
            raise ValueError("Multi-chain alignment needs align_chain for the primary pocket chain")
        sites = [site for site in self.protein if site[2] == "CA" and (not chain or site[4] == chain)]
        sequence = ["HIS" if x[3] in HIS else x[3] for x in sites]
        return sequence, coordinates(sites), [residue(site) for site in sites]

    def inventory(self, center, size):
        near = np.all(np.abs(coordinates(self.protein) - center) <= size / 2 + 4., axis=1)
        residues = {residue(s) for s, k in zip(self.protein, near, strict=True) if k}
        other = np.all(np.abs(coordinates(self.hetero) - center) <= size / 2, axis=1)
        components = defaultdict(list)
        for s, inside in zip(self.hetero, other, strict=True):
            if inside:
                components[s[4], s[14], s[15], s[3]].append(s)
        pocket_atoms = [s for s, keep in zip(self.protein, near, strict=True) if keep]
        pocket_xyz = coordinates(pocket_atoms)
        nearby = []
        for key, atoms in components.items():
            kind = "water" if key[3] in WATER else "metal" if atoms[0][1].upper() in METALS else "hetero"
            pose = coordinates(atoms)
            entry = {"label_asym_id": key[0], "auth_seq_id": key[1], "ins_code": key[2], "component": key[3],
                     "kind": kind, "centroid": pose.mean(axis=0).tolist(), "heavy_atoms": len(atoms)}
            if kind == "hetero" and len(atoms) >= 6 and pocket_atoms:
                close = np.min(np.square(pose[:, None] - pocket_xyz[None]).sum(axis=2), axis=0) < 4.5 ** 2
                contacts = {residue(pocket_atoms[i]) for i in np.flatnonzero(close)}
                entry["contact_residues"] = sorted(contacts)
                if len(contacts) >= 3 and np.linalg.norm(pose.mean(axis=0) - center) < 9.:
                    entry["kind"] = "bound_candidate"
            nearby.append(entry)
        return {
            "residues": sorted(residues),
            "alternate_residues": {key: val for key, val in self.alternatives.items() if key in residues},
            "histidines": {key: val for key, val in self.histidines.items() if key in residues},
            "nearby_components": nearby,
        }


@dataclass
class Frame:
    rotation: np.ndarray
    shift: np.ndarray
    ca_count: int = 0
    ca_rmsd: float = 0.
    residue_map: dict = field(default_factory=dict)

    def to_anchor(self, points):
        return points @ self.rotation + self.shift

    def from_anchor(self, points):
        return (points - self.shift) @ self.rotation.T


def align_to_anchor(anchor, source, anchor_center):
    aseq, apoints, alabels = anchor
    sseq, spoints, slabels = source
    matches = SequenceMatcher(None, aseq, sseq, autojunk=False).get_matching_blocks()
    aligned = [(i + k, j + k) for i, j, n in matches for k in range(n)]
    pairs = [(i, j) for i, j in aligned if np.linalg.norm(apoints[i] - anchor_center) <= 12.]
    if len(pairs) < 6:
        raise ValueError("Pocket alignment needs at least six matching nearby Cα atoms")
    ai, si = zip(*pairs)
    a, s = apoints[list(ai)], spoints[list(si)]
    ac, sc = a.mean(axis=0), s.mean(axis=0)
    u, singular, vt = np.linalg.svd((s - sc).T @ (a - ac))
    if singular[1] < 1e-4:
        raise ValueError("Pocket alignment has degenerate geometry")
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    shift = ac - sc @ rotation
    rmsd = float(np.sqrt(np.square(s @ rotation + shift - a).sum(axis=1).mean()))
    return Frame(rotation, shift, len(pairs), rmsd, {slabels[j]: alabels[i] for i, j in aligned})


@lru_cache(maxsize=1)
def feature_factory():
    return ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))


def ligand_roles(graph):
    roles = defaultdict(set)
    for feature in feature_factory().GetFeaturesForMol(graph):
        roles[feature.GetFamily()].update(feature.GetAtomIds())
    for atom in graph.GetAtoms():
        if atom.GetFormalCharge():
            roles["Positive" if atom.GetFormalCharge() > 0 else "Negative"].add(atom.GetIdx())
    roles["radii"] = np.array([Chem.GetPeriodicTable().GetRvdw(a.GetAtomicNum()) for a in graph.GetAtoms()])
    roles["symmetry"] = list(Chem.CanonicalRankAtoms(graph, breakTies=False))
    return roles


def receptor_roles(atom, histidines):
    _, _, name, code = atom[:4]
    if code in HIS and name in ("ND1", "NE2"):
        state = histidines[residue(atom)]
        if state in ("HIP", "HSP"):
            return {"Donor", "Positive"}
        if state in ("HID", "HSD"):
            return {"Donor" if name == "ND1" else "Acceptor"}
        if state in ("HIE", "HSE"):
            return {"Donor" if name == "NE2" else "Acceptor"}
        return {"Donor", "Acceptor"}
    if name in ("OG", "OG1", "OH"):
        return {"Donor", "Acceptor"}
    if name == "N" and code != "PRO":
        return {"Donor"}
    if name in ("O", "OXT", "OD1", "OE1", "OD2", "OE2"):
        return {"Acceptor", "Negative"} if code in ("ASP", "GLU") and name not in ("O", "OXT") else {"Acceptor"}
    if name in ("NZ", "NH1", "NH2", "NE", "ND2", "NE2", "NE1"):
        return {"Donor", "Positive"} if code in ("ARG", "LYS") else {"Donor"}
    return set()


class Contacts:
    """Residue-level distance fingerprints, including polar and ionic candidates."""

    def __init__(self, structure, frame, center, size):
        chains = {atom[13] for atom in structure.protein}
        metal = [atom for atom in structure.hetero if atom[13] in chains and atom[1].upper() in METALS]
        sites = structure.protein + metal
        native = coordinates(sites)
        indices = np.flatnonzero(np.all(np.abs(native - center) <= size / 2 + 5., axis=1))
        self.xyz = frame.to_anchor(native[indices])
        self.labels = [frame.residue_map.get(residue(sites[i]), residue(sites[i]))
                       if i < len(structure.protein) else "metal:" + sites[i][1].upper() for i in indices]
        self.atom_names = [sites[i][2] for i in indices]
        self.radii = np.array([Chem.GetPeriodicTable().GetRvdw(sites[i][1].capitalize())
                               if i < len(structure.protein) else 0. for i in indices])
        self.roles = [{"Metal"} if i >= len(structure.protein) else receptor_roles(sites[i], structure.histidines)
                      for i in indices]

    def fingerprint(self, pose, ligand):
        distance = np.square(pose[:, None] - self.xyz[None, :]).sum(axis=2)
        result = {(self.labels[j], "contact") for j in np.flatnonzero(np.min(distance, axis=0) <= 4.5 ** 2)}
        for receptor, donor, cutoff, kind in (
            ("Donor", "Acceptor", 3.5, "polar"), ("Acceptor", "Donor", 3.5, "polar"),
            ("Negative", "Positive", 4.0, "ionic"), ("Positive", "Negative", 4.0, "ionic"),
            ("Metal", "Acceptor", 2.9, "metal"),
        ):
            if ligand[donor]:
                close = np.min(distance[sorted(ligand[donor])], axis=0) <= cutoff ** 2
                result.update((self.labels[j], kind) for j in np.flatnonzero(close) if receptor in self.roles[j])
        return result

    def severe_clashes(self, pose, ligand):
        distance = np.square(pose[:, None] - self.xyz[None, :]).sum(axis=2)
        limit = np.square(0.70 * (ligand["radii"][:, None] + self.radii[None, :]))
        return int(np.sum((self.radii > 0.) & (distance < limit)))

    def anchor_points(self, pose, ligand):
        distance = np.square(pose[:, None] - self.xyz[None, :]).sum(axis=2)
        for partner, role, cutoff in (
            ("Metal", "Acceptor", 2.65), ("Donor", "Acceptor", 3.35), ("Acceptor", "Donor", 3.35),
            ("Positive", "Negative", 3.8), ("Negative", "Positive", 3.8),
        ):
            for atom in sorted(ligand[role]):
                close = np.flatnonzero(distance[atom] <= cutoff ** 2)
                candidates = [j for j in close if partner in self.roles[j]]
                if candidates:
                    j = min(candidates, key=lambda idx: distance[atom, idx])
                    site = self.labels[j] if partner == "Metal" else self.labels[j] + "@" + self.atom_names[j]
                    yield site, partner, role.lower(), atom, pose[atom]

    def atom_fingerprint(self, pose, ligand):
        return {(site, partner, role, ligand["symmetry"][atom])
                for site, partner, role, atom, _ in self.anchor_points(pose, ligand)}


def contact_recovery(reference, predicted):
    # Weight more specific contacts while retaining the packing footprint.
    weights = {"contact": 1, "polar": 2, "ionic": 3, "metal": 3}
    total = sum(weights[kind] for _, kind in reference)
    common = sum(weights[kind] for _, kind in reference & predicted)
    return common / total if total else 0.
