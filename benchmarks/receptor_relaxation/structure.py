"""Read selected observed protein sites and write traceable native receptor CIFs."""

from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np


STANDARD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
BACKBONE = frozenset(("N", "CA", "C", "O"))
METALS = frozenset(("MG", "MN", "ZN", "CA", "FE", "CU", "CO", "NI", "NA", "K"))
PROTEIN_ELEMENTS = frozenset(("C", "N", "O", "S", "H", "D"))
WATER = frozenset(("HOH", "DOD", "WAT"))
ATOM_FIELDS = (
    "id", "group_PDB", "type_symbol", "label_atom_id", "label_comp_id", "label_asym_id", "label_entity_id",
    "label_seq_id", "label_alt_id", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "pdbx_PDB_model_num",
    "auth_asym_id", "auth_seq_id", "pdbx_PDB_ins_code",
)


class InputError(ValueError):
    """An unsupported or ambiguous input, with structured audit details."""

    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


@dataclass(frozen=True)
class Site:
    element: str
    xyz: np.ndarray
    occupancy: float = 1.0


@dataclass(frozen=True)
class Residue:
    author_chain: str
    author_number: int
    insertion: str
    source_label_chain: str
    source_label_number: int | None
    name: str
    atoms: dict[str, Site]
    alternate: str

    @property
    def identity(self):
        return f"{self.author_chain}:{self.author_number}{self.insertion}:{self.name}"

    @property
    def heavy(self):
        return {name: site for name, site in self.atoms.items() if site.element not in {"H", "D"}}


@dataclass(frozen=True)
class Selection:
    residues: dict[int, Residue]
    fragment_ids: dict[int, str]
    fragments: list[tuple[int, ...]]
    spectators: list[Residue]
    center: np.ndarray
    audit: dict

    @property
    def all_atoms(self):
        return {(seq, name): site for seq, residue in self.residues.items() for name, site in residue.atoms.items()}

    @property
    def heavy_atoms(self):
        return {(seq, name): site for seq, residue in self.residues.items() for name, site in residue.heavy.items()}


def _alternate_code(code):
    return code.strip("\x00 .?")


def _site(atom):
    return Site(atom.element.name.upper(), np.array((atom.pos.x, atom.pos.y, atom.pos.z)), float(atom.occ))


def _read_residue(chain, residue):
    alternatives = {}
    for atom in residue:
        if not np.isfinite(atom.occ):
            raise InputError("Nonfinite occupancy", chain=chain, residue=str(residue.seqid))
        alt = _alternate_code(atom.altloc)
        if atom.occ > 0 and alt:
            alternatives[alt] = alternatives.get(alt, 0.0) + float(atom.occ)
    label = min(alternatives, key=lambda alt: (-alternatives[alt], alt)) if alternatives else ""
    atoms = {}
    for atom in residue:
        if atom.occ <= 0 or _alternate_code(atom.altloc) not in ("", label):
            continue
        name = atom.name.strip()
        if not name or name in atoms:
            raise InputError("Duplicate or empty selected atom identity", chain=chain, residue=str(residue.seqid), atom=name)
        site = _site(atom)
        if not np.isfinite(site.xyz).all():
            raise InputError("Nonfinite input coordinates", chain=chain, residue=str(residue.seqid), atom=name)
        atoms[name] = site
    return Residue(chain, residue.seqid.num, residue.seqid.icode.strip(), residue.subchain,
                   residue.label_seq, residue.name, atoms, label)


def _is_protein(residue):
    return (residue.entity_type == gemmi.EntityType.Polymer and
            (gemmi.find_tabulated_residue(residue.name).is_amino_acid() or residue.het_flag == "A"))


def _distance(residue, center):
    return min(np.linalg.norm(site.xyz - center) for site in residue.heavy.values())


def _sequential(a, b):
    if a.source_label_number is not None and b.source_label_number is not None:
        return b.source_label_number == a.source_label_number + 1
    if b.author_number == a.author_number:
        return bool(b.insertion and b.insertion > a.insertion)
    return b.author_number == a.author_number + 1


def _fragmentize(sequence, center):
    fragments = [[sequence[0]]]
    gaps = []
    for previous, current in zip(sequence, sequence[1:]):
        distance = float(np.linalg.norm(previous.atoms["C"].xyz - current.atoms["N"].xyz))
        if _sequential(previous, current) and 1.0 <= distance <= 1.75:
            fragments[-1].append(current)
            continue
        ends = [float(_distance(r, center)) for r in (previous, current)]
        gap = {"left": previous.identity, "right": current.identity, "peptide_distance_A": distance,
               "end_distances_to_center_A": ends}
        if distance < 2.2 or min(ends) <= 12:
            raise InputError("Ambiguous or pocket-proximal peptide break", gap=gap)
        if previous.source_label_number is not None and current.source_label_number is not None:
            gap["absent_label_residues"] = max(0, current.source_label_number - previous.source_label_number - 1)
        else:
            gap["absent_author_numbers"] = max(0, current.author_number - previous.author_number - 1)
        gaps.append(gap)
        fragments.append([current])
    if min(map(len, fragments)) < 2:
        raise InputError("An isolated observed residue cannot define a standard protein fragment", gaps=gaps)
    return fragments, gaps


def _has_metal(residue):
    return any(gemmi.Element(site.element).is_metal for site in residue.heavy.values())


def _connection_checks(structure, selected):
    identifiers = {(r.author_chain, r.author_number, r.insertion, r.name) for r in selected}
    for connection in structure.connections:
        kind = connection.type.name.lower()
        if kind not in ("covale", "disulf"):
            continue
        identifiers_for_link = [
            (p.chain_name, p.res_id.seqid.num, p.res_id.seqid.icode.strip(), p.res_id.name)
            for p in (connection.partner1, connection.partner2)
        ]
        active = [identifier in identifiers for identifier in identifiers_for_link]
        if any(active) and (kind != "disulf" or not all(active)):
            raise InputError("Unsupported covalent connection involves a selected protein site",
                             connection=identifiers_for_link, connection_type=kind)


def read_selection(path: Path, chains, center, omit=()):
    assigned_row_ids = False
    if path.suffix.lower() in (".cif", ".mmcif"):
        document = gemmi.cif.read_file(str(path))
        block = document.sole_block()
        sites = block.get_mmcif_category("_atom_site.", raw=True)
        if sites and "id" not in sites:
            # Native receptor CIFs can omit the presentation-only row ID.
            sites["id"] = [str(i) for i in range(1, len(sites["Cartn_x"]) + 1)]
            block.set_mmcif_category("_atom_site.", sites, raw=True)
            assigned_row_ids = True
        structure = gemmi.make_structure_from_block(block)
    else:
        structure = gemmi.read_structure(str(path), merge_chain_parts=False)
    if not len(structure):
        raise InputError("No coordinate models in receptor input")
    structure.setup_entities()
    model = structure[0]
    requested = set(chains)
    selected_chains = []
    unselected = []
    heterogens = []
    known_chains = set()
    for chain in model:
        groups = {}
        for residue in chain:
            polymer = _is_protein(residue)
            parsed = _read_residue(chain.name, residue)
            if polymer:
                known_chains.add(chain.name)
                if chain.name in requested:
                    groups.setdefault(residue.subchain, []).append(parsed)
                elif parsed.heavy:
                    unselected.append({"residue": parsed.identity, "distance_to_center_A": float(_distance(parsed, center))})
            elif parsed.heavy:
                heterogens.append(parsed)
        selected_chains.extend(groups.values())
    if requested - known_chains:
        raise InputError("A requested author chain has no protein in the first model",
                         missing_chains=sorted(requested - known_chains), available_chains=sorted(known_chains))
    if not selected_chains:
        raise InputError("No protein residues selected")
    protein = [res for chain in selected_chains for res in chain]
    identifiers = [res.identity for res in protein]
    if len(identifiers) != len(set(identifiers)):
        raise InputError("Author chain and residue identities are ambiguous")
    missing = {r.identity: sorted(BACKBONE - r.heavy.keys()) for r in protein if BACKBONE - r.heavy.keys()}
    unknown = [r.identity for r in protein if r.name not in STANDARD or
               any(site.element not in PROTEIN_ELEMENTS for site in r.atoms.values())]
    if missing or unknown:
        raise InputError("Selected protein has missing backbone or unsupported residue chemistry",
                         missing_backbone=missing, unsupported_protein_residues=unknown)
    for residue in protein:
        for a, b in (("N", "CA"), ("CA", "C"), ("C", "O")):
            span = float(np.linalg.norm(residue.atoms[a].xyz - residue.atoms[b].xyz))
            if not 1.0 <= span <= 1.75:
                raise InputError("Implausible observed backbone bond", residue=residue.identity, atoms=(a, b), length_A=span)
    _connection_checks(structure, protein)
    coordinates = np.array([site.xyz for residue in protein for site in residue.heavy.values()])
    pocket = sum(1 for r in protein if _distance(r, center) <= 8)
    if not pocket:
        raise InputError("The 8 Å region around the supplied center contains no selected protein heavy atoms")
    spectators, removed, unsupported = [], [], []
    matched_omit = set()
    heterogen_counts = {identity: 0 for identity in omit}
    for residue in heterogens:
        if residue.identity in heterogen_counts:
            heterogen_counts[residue.identity] += 1
        xyz = np.array([site.xyz for site in residue.heavy.values()])
        to_center = float(np.linalg.norm(xyz - center, axis=1).min())
        to_protein = float(min(np.linalg.norm(coordinates - point, axis=1).min() for point in xyz))
        audit = {"residue": residue.identity, "nearest_center_A": to_center, "nearest_protein_A": to_protein,
                 "elements": sorted({site.element for site in residue.heavy.values()})}
        if _has_metal(residue):
            if (len(residue.heavy) == 1 and set(audit["elements"]) <= METALS and to_center > 16
                    and to_protein > 4 and not residue.alternate and residue.identity not in heterogen_counts):
                spectators.append(residue)
                removed.append({**audit, "action": "fixed distant ion retained in docking CIFs"})
            else:
                unsupported.append({**audit, "reason": "metal is not an eligible distant spectator"})
        elif residue.name in WATER:
            removed.append({**audit, "action": "observed water omitted"})
            if residue.identity in heterogen_counts:
                matched_omit.add(residue.identity)
        elif residue.identity in heterogen_counts and to_protein >= 1.95:
            removed.append({**audit, "action": "explicitly excluded nonpolymer"})
            matched_omit.add(residue.identity)
        else:
            unsupported.append({**audit, "reason": "nonpolymer requires explicit omission without a close covalent contact"})
    unresolved = set(omit) - matched_omit
    if unsupported or unresolved or any(value > 1 for value in heterogen_counts.values()):
        raise InputError("Unsupported nonprotein chemistry or ambiguous omission", unsupported=unsupported,
                         unresolved_omissions=sorted(unresolved), omission_match_counts=heterogen_counts,
                         observed_nonprotein_dispositions=removed)
    fragments, gaps = [], []
    for chain in selected_chains:
        split, skipped = _fragmentize(chain, center)
        fragments.extend(split)
        gaps.extend(skipped)
    mapping = {}
    output_chains = {}
    sequence = []
    for index, fragment in enumerate(fragments, 1):
        identifiers = []
        for residue in fragment:
            seq = len(mapping) + 1
            mapping[seq] = residue
            output_chains[seq] = f"P{index}"
            identifiers.append(seq)
        sequence.append(tuple(identifiers))
    audit = {"input_model": model.num, "models_in_file": len(structure), "selected_author_chains": list(chains),
             "assigned_missing_mmcif_atom_row_ids": assigned_row_ids,
             "n_selected_heavy_atoms": len(coordinates), "n_pocket_residues": pocket,
             "unselected_protein": unselected, "nonprotein_dispositions": removed, "gaps": gaps,
             "residue_mapping": [{"output_label_chain": output_chains[seq], "output_label_seq": seq,
                 "author_chain": r.author_chain, "author_seq": r.author_number, "insertion_code": r.insertion,
                 "source_label_chain": r.source_label_chain, "source_label_seq": r.source_label_number,
                 "residue": r.name, "chosen_altloc": r.alternate} for seq, r in mapping.items()]}
    return Selection(mapping, output_chains, sequence, spectators, center, audit)


def write_cif(stream, selection, atoms, histidines=None, *, for_openmm=False):
    document = gemmi.cif.Document()
    block = document.add_new_block("receptor")
    block.init_loop("_entity_poly.", ("entity_id", "type")).add_row(["1", "'polypeptide(L)'"])
    table = block.init_loop("_atom_site.", ATOM_FIELDS)
    ordered = sorted(atoms.items(), key=lambda item: item[0][0])
    for index, ((seq, name), site) in enumerate(ordered, 1):
        residue = selection.residues[seq]
        chain = selection.fragment_ids[seq]
        author_chain = chain if for_openmm else residue.author_chain
        author_seq = str(seq if for_openmm else residue.author_number)
        insertion = "?" if for_openmm else residue.insertion or "?"
        table.add_row([str(index), "ATOM", site.element, gemmi.cif.quote(name), residue.name, chain, "1",
                       str(seq), ".", *[f"{value:.10f}" for value in site.xyz], f"{site.occupancy:.8g}",
                       "1", gemmi.cif.quote(author_chain) if author_chain else "?", author_seq, insertion])
    if not for_openmm:
        for index, residue in enumerate(selection.spectators, 1):
            name, site = next(iter(residue.heavy.items()))
            table.add_row([str(len(ordered) + index), "HETATM", site.element, gemmi.cif.quote(name), residue.name,
                           f"I{index}", "2", str(index), ".", *[f"{value:.10f}" for value in site.xyz],
                           f"{site.occupancy:.8g}", "1", gemmi.cif.quote(residue.author_chain) if residue.author_chain else "?",
                           str(residue.author_number), residue.insertion or "?"])
    if histidines:
        block.set_pair("_fixed_dock_prep.schema", "histidine-v1")
        block.set_pair("_fixed_dock_prep.pH", "7.0")
        table = block.init_loop("_fixed_dock_histidine.", ("model", "label_asym_id", "label_seq_id",
                                                          "pdbx_PDB_ins_code", "state"))
        for seq, variant in sorted(histidines.items()):
            table.add_row(["1", selection.fragment_ids[seq], str(seq), selection.residues[seq].insertion or "?", variant])
    stream.write(document.as_string())
