"""Receptor identity mapping shared by pocket preparation and contact reports."""

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path

import gemmi
import numpy as np

from benchmarks.run import ATOM_FIELDS, METALS, rows


@dataclass(frozen=True, order=True)
class Residue:
    label_chain: str
    label_seq: str
    insertion: str
    auth_chain: str
    auth_seq: str
    residue: str
    kind: str

    @property
    def site_id(self):
        author = (self.auth_chain, self.auth_seq) if not self.label_seq else None
        return self.label_chain, self.label_seq, self.insertion, author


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


def receptor_records(path, chain):
    """Keep native atom selection and the original ATOM trace identities separately."""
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
    atoms, correspondence = [], {}
    for key, group in groups.items():
        # A deposited residue can have modified and unmodified alternatives.
        # Match the original ATOM sequence while scoring the selected chemistry.
        trace = [s for s in group if s[0] == "ATOM" and s[2] == "CA" and s[1].upper() == "C"]
        if trace:
            correspondence[key] = max(trace, key=lambda s: float(s[11]))[3]
        for s in selected_sites(group):
            if s[1].upper() in ("H", "D"):
                continue
            kind = "metal" if s[1].upper() in METALS else "protein"
            atoms.append((Residue(s[4], s[6], s[15], s[13], s[14], s[3], kind), s))
    if not any(r.kind == "protein" for r, _ in atoms):
        raise ValueError("No protein atoms left after chain selection")
    return atoms, correspondence


def receptor_sites(path, chain):
    """Match native first-model selection, polymer filtering and alternate sites."""
    return receptor_records(path, chain)[0]


def nonpolymer_heavy_sites(block):
    polymers = {entity for (entity,) in rows(block, "_entity_poly.", ("entity_id",))}
    return (s for s in first_model_sites(block) if s[0] == "HETATM" and s[5] not in polymers
            and s[1].upper() not in ("H", "D") and s[3] not in ("HOH", "DOD"))


def cocrystal_sites(block, instance):
    """Resolve the deposited ligand once, in the first model."""
    label, separator, number = instance.partition(":")
    if not label or (separator and not number):
        raise ValueError("Use a ligand label chain or an author chain:residue pair")
    if separator:
        sites = [s for s in nonpolymer_heavy_sites(block)
                 if s[13] == label and s[14] + s[15] == number]
    else:
        sites = [s for s in nonpolymer_heavy_sites(block) if s[4] == label]
    if len({(s[3], s[4], s[6], s[14], s[15]) for s in sites}) != 1:
        raise ValueError("The co-crystal selection must identify exactly one ligand residue")
    return sites


def separate_site(source, instance, destination):
    """Remove all atoms of the box-defining residue from a prepared copy.

    Receptor typing normally ignores nonpolymer heavy atoms except metals.
    Removing the whole residue also covers ligands containing a metal, hydrogens,
    unused alternate positions and copies in subsequent models.
    """
    destination = Path(destination)
    if destination.exists() or destination.is_symlink() or Path(source).resolve() == destination.resolve():
        raise ValueError("Use a fresh destination for the box-only receptor")
    doc = gemmi.cif.read_file(str(source))
    block = doc.sole_block()
    sites = cocrystal_sites(block, instance)
    points = [position(s) for s in selected_sites(sites)]
    if not points:
        raise ValueError("The co-crystal selection has no occupied heavy-atom sites")
    identity = (3, 4, 5, 6, 14, 15)
    residue = tuple(sites[0][j] for j in identity)
    table = _atom_table(block)
    remove = [i for i, row in enumerate(table) if row.str(0) == "HETATM"
              and tuple(row.str(j) if row.has(j) else "" for j in identity) == residue]
    if len(remove) < len(sites):
        raise ValueError("Could not remove the complete box-defining ligand")
    for i in reversed(remove):
        table.remove_row(i)
    # A full deposition may also describe the marker in connectivity,
    # chemical component or title records. Only feed the receptor readers
    # the two categories that determine receptor identity and geometry.
    output = gemmi.cif.Document()
    receptor = output.add_new_block("box_receptor")
    for name in ("_entity_poly.", "_atom_site."):
        category = block.get_mmcif_category(name, raw=True)
        if category:
            receptor.set_mmcif_category(name, category, raw=True)
    output.write_file(str(destination))
    return points


def pocket_center(receptor, chain, center, ligand_chain, residue_ids):
    if center is not None:
        return center
    if ligand_chain:
        block = gemmi.cif.read_file(str(receptor)).sole_block()
        sites = cocrystal_sites(block, ligand_chain)
        points = [position(s) for s in selected_sites(sites)]
    else:
        requested = set(residue_ids or ())
        selected = [(res, s) for res, s in receptor_sites(receptor, chain)
                    if res.kind == "protein" and s[2] == "CA" and s[1].upper() == "C"
                    and (res.label_seq or res.auth_seq + res.insertion) in requested]
        if len(selected) != len(requested) or {res.label_seq or res.auth_seq + res.insertion for res, _ in selected} != requested:
            raise ValueError("The selected Cα residues are missing or ambiguous")
        points = [position(s) for _, s in selected]
    if not points:
        raise ValueError("The selected pocket has no occupied heavy atom sites")
    return [math.fsum(axis) / len(points) for axis in zip(*points, strict=True)]
