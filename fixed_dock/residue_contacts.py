"""Project soft directional contacts from original co-crystals to a prepared pocket.

Each entry is the strongest compatible atom pair for a residue and channel.
These are geometric features for ranking poses, not measured bond strengths.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski
from scipy.spatial import cKDTree

from .receptor import position, receptor_records


CHANNELS = ("proximity", "hydrophobic", "aromatic", "ligand_cation", "ligand_anion",
            "ligand_donor_backbone", "ligand_donor_sidechain", "ligand_acceptor_backbone",
            "ligand_acceptor_sidechain")
_AMINE = Chem.MolFromSmarts("[N;X3;H1,H2;!$(N-[C,S,P]=[O,S,N])]")
_ACID = Chem.MolFromSmarts("[O;D1]~[C,S,P](~[O;D1])")
_OXYANION = Chem.MolFromSmarts("[O-;D1]-[C,P,S;+0]=[O;D1;+0]")
_AMIDINIUM = Chem.MolFromSmarts("[N+]=C-[N;+0]")
_NITRO = Chem.MolFromSmarts("[O-;D1]-[N+]=[O;D1;+0]")


def sequence_pairs(target, source):
    """Share the identity match used for Cα alignment, including across missing loops."""
    matches = SequenceMatcher(None, target, source, autojunk=False).get_matching_blocks()
    return [(i + k, j + k) for i, j, count in matches for k in range(count)]


def ordered_ca(atoms, chain, center=None):
    """Return the chosen label chain and the ordered residue-to-Cα mapping."""
    chains = defaultdict(list)
    for res, site in atoms:
        if res.kind == "protein" and site[2] == "CA" and site[1].upper() == "C":
            chains[res.label_chain].append((res, position(site)))
    if not chains:
        raise ValueError("No protein Cα atoms for alignment")
    if not chain:
        if center is None:
            raise ValueError("A pocket center is required to choose an alignment chain")

        def local_count(label):
            return sum(np.linalg.norm(p - center) < 12. for _, p in chains[label])

        chain = min(chains, key=lambda c: (-local_count(c), c))
    if not chains[chain]:
        raise ValueError(f"No Cα positions for chain {chain}")
    use_label = all(res.label_seq for res, _ in chains[chain])

    def residue_order(item):
        res, _ = item
        number = res.label_seq if use_label else res.auth_seq
        try:
            return int(number), res.insertion
        except ValueError as exc:
            raise ValueError(f"Unordered Cα residue {res.label_chain}/{number}") from exc

    rows = sorted(chains[chain], key=residue_order)
    if len({residue_order(row) for row in rows}) != len(rows):
        raise ValueError("Ambiguous Cα residue numbering")
    residues, points = zip(*rows, strict=True)
    return chain, residues, np.asarray(points)


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1.e-7)


def _histidine_states(path):
    """Use the same model, chain, residue and insertion key as the native reader."""
    block = gemmi.cif.read_file(str(path)).sole_block()
    if not block.find_mmcif_category("_fixed_dock_histidine."):
        return {}
    fields = ("model", "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code", "state")
    table = block.find("_fixed_dock_histidine.", fields)
    schema = block.find_value("_fixed_dock_prep.schema")
    ph = gemmi.cif.as_number(block.find_value("_fixed_dock_prep.pH") or "?")
    if not table or gemmi.cif.as_string(schema or "?") != "histidine-v1" or not 0 <= ph <= 14:
        raise ValueError("Invalid histidine annotations")
    states = {}
    for row in table:
        key = tuple(row.str(i) for i in range(4))
        state = row.str(4)
        if not all(key[:3]) or key in states or state not in ("HID", "HIE", "HIP"):
            raise ValueError("Invalid or repeated histidine annotation")
        states[key] = state
    return states


def _protein_roles(site, state=None):
    # An unspecified histidine can participate from either side of a hydrogen bond.
    name, aa = site[2], site[3]
    histidine = aa in ("HIS", "HID", "HIE", "HIP", "HSD", "HSE", "HSP") and name in ("ND1", "NE2")
    hydroxyl = name in ("OG", "OG1", "OH")
    amine = name in ("NZ", "NH1", "NH2", "NE", "ND2", "NE2", "NE1")
    oxygen = name in ("O", "OXT", "OD1", "OE1", "OD2", "OE2")
    donor = histidine or hydroxyl or amine or (name == "N" and aa != "PRO")
    acceptor = histidine or hydroxyl or oxygen
    cation = amine and aa in ("ARG", "LYS")
    if histidine and state:
        donor = state == "HIP" or (name == "ND1") == (state == "HID")
        acceptor = not donor
        cation = state == "HIP"
    anion = oxygen and aa in ("ASP", "GLU") and name not in ("O", "OXT")
    aromatic = aa in ("PHE", "TYR", "TRP", "HIS") and name not in ("C", "CA", "CB", "N", "O")
    return (donor, acceptor, cation, anion, site[1].upper() in ("C", "S"), aromatic,
            name in ("C", "N", "O", "CA", "OXT"))


@dataclass(frozen=True)
class ContactReceptor:
    residues: tuple
    sequence: tuple
    coordinates: np.ndarray
    residue_index: np.ndarray
    roles: np.ndarray
    directions: np.ndarray
    tree: cKDTree

    @classmethod
    def read(cls, path, chain):
        atoms, correspondence = receptor_records(path, chain)
        # Contact transfer uses positions with an ATOM Cα. Keep all modified
        # residues in native docking and in the separate alignment trace.
        _, residues, _ = ordered_ca([(r, s) for r, s in atoms if r.site_id in correspondence], chain)
        sequence = tuple(correspondence[r.site_id] for r in residues)
        index = {res: i for i, res in enumerate(residues)}
        pairs = sorted(((index[res], s) for res, s in atoms if res in index), key=lambda row: row[0])
        ids = np.asarray([i for i, _ in pairs])
        xyz = np.asarray([position(s) for _, s in pairs])
        states = _histidine_states(path)
        roles = np.asarray([_protein_roles(s, states.get((s[12], s[4], s[6], s[15])))
                            for _, s in pairs], bool)
        tree = cKDTree(xyz)
        # Approximate the outward direction from bonds inside a residue and across peptide links.
        i, j = tree.query_pairs(1.91, output_type="ndarray").T
        names = np.array([s[2] for _, s in pairs])
        peptide = ((names[i] == "C") & (names[j] == "N")) | ((names[i] == "N") & (names[j] == "C"))
        keep = (ids[i] == ids[j]) | ((np.abs(ids[i] - ids[j]) == 1) & peptide)
        i, j = i[keep], j[keep]
        outward = np.zeros_like(xyz)
        bonds = _unit(xyz[i] - xyz[j])
        np.add.at(outward, i, bonds)
        np.add.at(outward, j, -bonds)
        return cls(residues, sequence, xyz, ids, roles, _unit(outward), tree)


def _ligand_roles(molecule, *, supplied=False):
    roles = np.zeros((molecule.GetNumAtoms(), 6), bool)
    for k, match in enumerate((Lipinski._HDonors, Lipinski._HAcceptors)):
        for indices in match(molecule):
            roles[indices[0], k] = True
    for i, atom in enumerate(molecule.GetAtoms()):
        roles[i, 2:] = (atom.GetFormalCharge() > 0, atom.GetFormalCharge() < 0,
                        atom.GetAtomicNum() in (6, 9, 16, 17, 35, 53), atom.GetIsAromatic())
    if supplied:
        # A particular Lewis structure can localize delocalized charge. Only
        # share it between resonance partners, never with a protonated acid OH.
        for _, _, oxo in molecule.GetSubstructMatches(_OXYANION):
            roles[oxo, 3] = True
        for _, _, nitrogen in molecule.GetSubstructMatches(_AMIDINIUM):
            roles[nitrogen, 2] = True
        for oxygen, nitrogen, _ in molecule.GetSubstructMatches(_NITRO):
            roles[oxygen, 3] = roles[nitrogen, 2] = False
        return roles
    # Keep the original ionizable-group evidence for inferred protonation.
    for match in molecule.GetSubstructMatches(_AMINE):
        roles[match[0], 2] = True
    for match in molecule.GetSubstructMatches(_ACID):
        roles[match[0], 3] = roles[match[2], 3] = True
    return roles


def _ramp(values, start, end):
    return np.clip((values - start) / (end - start), 0., 1.)


def contacts(protein, molecule, poses, *, supplied=False):
    """Return a (poses, residues, channels) float32 array of soft contacts."""
    xyz = np.asarray(poses, float)
    if xyz.ndim != 3 or xyz.shape[1:] != (molecule.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
        raise ValueError("Expected finite ligand coordinates for each pose")
    lig = _ligand_roles(molecule, supplied=supplied)
    outward = np.zeros_like(xyz)
    for bond in molecule.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        vector = _unit(xyz[:, i] - xyz[:, j])
        outward[:, i] += vector
        outward[:, j] -= vector
    axis = _unit(outward)
    pairs = cKDTree(xyz.reshape(-1, 3)).sparse_distance_matrix(protein.tree, 5., output_type="ndarray")
    p, i = np.divmod(pairs["i"], xyz.shape[1])
    j, r = pairs["j"], pairs["v"]
    res = protein.residue_index[j]
    out = np.zeros((len(xyz), len(protein.residues), len(CHANNELS)), np.float32)

    def add(channel, keep, value):
        np.maximum.at(out[:, :, channel], (p[keep], res[keep]), value[keep].astype(np.float32))

    roles = protein.roles
    add(0, slice(None), .32 * _ramp(r, 2., 2.8) * _ramp(r, 4.95, 3.95))
    add(1, lig[i, 4] & roles[j, 4], .62 * _ramp(r, 2.5, 3.5) * _ramp(r, 5., 4.1))
    add(2, lig[i, 5] & roles[j, 5], .70 * _ramp(r, 2.5, 3.3) * _ramp(r, 5., 4.1))
    ionic = 1.80 * _ramp(r, 1.8, 2.6) * _ramp(r, 4.8, 3.3)
    add(3, lig[i, 2] & roles[j, 3], ionic)
    add(4, lig[i, 3] & roles[j, 2], ionic)
    direction = (protein.coordinates[j] - xyz[p, i]) / np.maximum(r[:, None], 1.e-6)
    u = np.einsum("ij,ij->i", direction, axis[p, i])
    z = -np.einsum("ij,ij->i", direction, protein.directions[j])
    angular = .20 + .80 * _ramp(u, -.4, .6) * _ramp(z, -.4, .6)
    hbond = 1.50 * _ramp(r, 2., 2.7) * _ramp(r, 3.85, 3.05) * angular
    for k in range(2):
        match = lig[i, k] & roles[j, 1 - k]
        add(5 + 2 * k, match & roles[j, 6], hbond)
        add(6 + 2 * k, match & ~roles[j, 6], hbond)
    return out


def project_complex(target_sequence, protein, molecule, coordinates, *, supplied=False):
    """Transfer only observed contacts with a matching residue in the docking receptor."""
    observed = contacts(protein, molecule, coordinates[None], supplied=supplied)[0]
    return [dict(target_index=i, source=asdict(protein.residues[j]), values=observed[j].tolist(),
                 alignment_residue=protein.sequence[j])
            for i, j in sequence_pairs(target_sequence, protein.sequence) if observed[j].any()]


def contact_library(protein, records):
    """Validate the sparse contact records against this specific receptor."""
    library = {}
    for record in records:
        if "contacts" not in record:
            continue
        rows = np.zeros((len(protein.residues), len(CHANNELS)), np.float32)
        seen = set()
        for row in record["contacts"]:
            i = row["target_index"]
            if type(i) is not int or not 0 <= i < len(rows) or i in seen:
                raise ValueError("Invalid or repeated target residue in a template contact record")
            seen.add(i)
            values = np.asarray(row["values"], np.float32)
            if (values.shape != (len(CHANNELS),) or not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1.8))
                    or protein.sequence[i] != row.get("alignment_residue", row["source"]["residue"])):
                raise ValueError("Template contacts disagree with the prepared receptor or contact format")
            rows[i] = values
        library[record["source_id"]] = rows
    return library


def overlap_scores(plan, protein, library, poses, *, supplied=False):
    """Compare each candidate to its weighted historical contact profile, if available."""
    prior = np.zeros((len(protein.residues), len(CHANNELS)), float)
    weight_sum = 0.
    used = []
    for row in plan.templates:
        values = library.get(row.source_id)
        if values is None:
            continue
        weight = np.exp(1.5 * row.tanimoto - .65 * row.alignment_rmsd)
        prior += weight * values / np.sqrt((values * values).sum() + .6)
        weight_sum += weight
        used.append(row.source_id)
    mask = prior.any(axis=1)
    if not mask.any() or not len(poses):
        return None, []
    reference = (prior[mask] / weight_sum).astype(np.float32).ravel()
    scores = []
    for start in range(0, len(poses), 160):
        values = contacts(protein, plan.query, poses[start:start + 160], supplied=supplied)
        scores.append(values[:, mask, :].reshape(len(values), -1) @ reference)
    return np.concatenate(scores), used
