"""Prepare local co-crystals or already aligned bound ligands for reuse."""

import csv
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.ligand_preparation import _preserves_stereo
from benchmarks.pose_ranking.history import HistoryTemplate, graph_key
from benchmarks.run import place, read_ccd_block
from .inputs import (Record, heavy_graph, ligand_records, receptor_input, suffix,
                     supplied_protonation, validate_molecule)
from .residue_contacts import CHANNELS, ContactReceptor, ordered_ca, project_complex, sequence_pairs
from .receptor import nonpolymer_heavy_sites, pocket_center, position, receptor_sites, selected_sites


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def trace(receptor, chain, center=None):
    """Choose the primary pocket chain for alignment, preserving the docking chain selection."""
    chosen, residues, points = ordered_ca(receptor_sites(receptor, chain), chain, center)
    return chosen, tuple(res.residue for res in residues), points


def alignment(anchor, source, center):
    """Weighted local least-squares fit using only paired protein Cα atoms."""
    _, a, target = anchor
    _, b, mobile = source
    pairs = sequence_pairs(a, b)
    if len(pairs) < 20 or len(pairs) < .6 * min(len(a), len(b)):
        raise ValueError("Fewer than 20 shared Cα atoms or less than 60% sequence correspondence")
    ii, jj = np.asarray(pairs).T
    target, mobile = target[ii], mobile[jj]
    radius = np.linalg.norm(target - center, axis=1)
    near = radius < 14
    if near.sum() < 8 or (radius < 10).sum() < 3:
        raise ValueError("Too few shared Cα atoms near the pocket")
    weights = 1 / (1 + (radius / 11) ** 4)
    weights[radius > 20] = 0
    initial = weights.copy()
    for _ in range(4):
        weights /= weights.sum()
        p, q = weights @ mobile, weights @ target
        u, s, vt = np.linalg.svd(((mobile - p) * weights[:, None]).T @ (target - q))
        if s[1] < .05:
            raise ValueError("The local Cα trace cannot define a unique rigid transform")
        sign = np.eye(3)
        sign[-1, -1] = np.sign(np.linalg.det(u @ vt))
        rotation = u @ sign @ vt
        shift = q - p @ rotation
        distance = np.linalg.norm(mobile @ rotation + shift - target, axis=1)
        weights = initial / (1 + (distance / 1.25) ** 4)
    kept = near & (distance < 2.25)
    if kept.sum() < 8 or kept.sum() < .55 * near.sum():
        raise ValueError("Insufficient local protein alignment support")
    rmsd = float(np.sqrt(np.mean(distance[kept] ** 2)))
    if rmsd > 1.5:
        raise ValueError(f"Pocket Cα RMSD {rmsd:.2f} Å exceeds 1.5 Å")
    return dict(rotation=rotation.tolist(), shift=shift.tolist(), ca_rmsd_A=rmsd,
                aligned_ca=int(kept.sum()), local_ca=int(near.sum()))


def deposited_ligand(receptor, chain, ccd, author_first=False):
    """Map deposited ligand atoms by CCD name. Exclude incomplete or ambiguous copies."""
    block = ccd if isinstance(ccd, gemmi.cif.Block) else gemmi.cif.read(str(ccd)).sole_block()
    component = gemmi.cif.as_string(block.find_value("_chem_comp.id") or block.name)
    mol = heavy_graph(read_ccd_block(block)[0])
    validate_molecule(mol)
    structure = gemmi.cif.read_file(str(receptor)).sole_block()
    label, _, number = chain.partition(":")
    sites = [s for s in nonpolymer_heavy_sites(structure) if s[3] == component
             and (not number or s[14] + s[15] == number)]
    for field in ((13, 4) if author_first else (4, 13)):
        matched = [s for s in sites if s[field] == label]
        if matched:
            break
    if len({(s[4], s[14], s[15]) for s in matched}) != 1:
        raise ValueError(f"Expected one {component} at {chain}. Select a specific chain:residue")
    names = [a.GetProp("ccd_name") for a in mol.GetAtoms()]
    coords = {s[2]: s for s in selected_sites(matched)}
    if len(coords) != len(names) or set(coords) != set(names):
        raise ValueError("The deposited ligand and CCD heavy atom names differ")
    for atom, name in zip(mol.GetAtoms(), names, strict=True):
        if coords[name][1].upper() != atom.GetSymbol().upper():
            raise ValueError(f"The deposited ligand and CCD elements differ at {name}")
    xyz = np.array([position(coords[name]) for name in names])
    if not _preserves_stereo(place(mol, xyz)):
        raise ValueError("Deposited ligand coordinates disagree with CCD stereochemistry")
    return mol, xyz, component


def from_complex(spec, anchor, center, contact_sequence):
    structure, chain, ligand_id, component = spec
    path, ccd = Path(structure), Path(component)
    with TemporaryDirectory() as temporary:
        rec, label = receptor_input(path, Path(temporary), chain)
        source = trace(rec, label)
        transform = alignment(anchor, source, center)
        block = gemmi.cif.read(str(ccd)).sole_block()
        supplied = supplied_protonation(Record(block.name, block))
        mol, xyz, name = deposited_ligand(rec, ligand_id, block, suffix(path) in (".pdb", ".ent"))
        contacts = project_complex(contact_sequence, ContactReceptor.read(rec, label), mol, xyz,
                                   supplied=supplied)
    points = xyz @ np.asarray(transform["rotation"]) + transform["shift"]
    note = dict(source_id=f"{path.name}/{chain}/{ligand_id}/{name}", kind="complex",
                protein_chain=label, structure_sha256=digest(path), ccd_sha256=digest(ccd), contacts=contacts, **transform)
    return mol, points, note


def sources(args, anchor, center, contact_sequence):
    for spec in args.template:
        yield from_complex(spec, anchor, center, contact_sequence)
    for path in args.bound:
        if suffix(path) not in (".sdf", ".sd", ".mol", ".mol2"):
            raise ValueError("--bound needs SDF, MOL or MOL2 with observed coordinates in the target frame")
        checksum = digest(path)
        count = 0
        for count, record in enumerate(ligand_records(path), 1):
            if record.error:
                raise ValueError(f"{path.name} record {count} failed. {record.error}")
            mol = heavy_graph(record.payload)
            validate_molecule(mol)
            if not mol.GetNumConformers() or not mol.GetConformer().Is3D():
                raise ValueError(f"{path.name} record {count} needs a 3D conformer in the target frame")
            note = dict(source_id=f"{path.name}/{count}/{record.name}", kind="aligned",
                        source_sha256=checksum, ca_rmsd_A=0.)
            yield mol, mol.GetConformer().GetPositions(), note
        if not count:
            raise ValueError(f"No ligands in {path}")


def check_geometry(mol, points, center):
    if points.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite coordinates for all template atoms")
    if (np.linalg.norm(points.mean(0) - center) > 7.5
            or np.mean(np.linalg.norm(points - center, axis=1) < 10.) < .60):
        raise ValueError("The mapped template does not occupy the selected pocket")
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if not .25 <= np.linalg.norm(points[i] - points[j]) <= 4.:
            raise ValueError("Unphysical bond length in a bound template")


def write_contacts(directory, protein, records):
    """Store observed contacts separately from already aligned ligand coordinates."""
    templates = [dict(source_id=row["source_id"], contacts=row.pop("contacts"))
                 for row in records if "contacts" in row]
    manifest = dict(format=1, channels=CHANNELS, sequence=protein.sequence, residues=[asdict(r) for r in protein.residues],
                    templates=templates)
    path = directory / "contacts.json"
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    with (directory / "residue-contacts.tsv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["template", "source_chain", "source_number", "source_residue", "alignment_residue",
                         "target_chain", "target_number",
                         "target_label_seq", "residue", *CHANNELS])
        for row in templates:
            for contact in row["contacts"]:
                src = contact["source"]
                res = protein.residues[contact["target_index"]]
                writer.writerow([row["source_id"], src["auth_chain"], src["auth_seq"] + src["insertion"],
                                 src["residue"], contact["alignment_residue"], res.auth_chain,
                                 res.auth_seq + res.insertion, res.label_seq, res.residue,
                                 *(f"{v:.6g}" for v in contact["values"])])
    return digest(path)


def load_contacts(path, profile, receptor):
    """Check the coordinate frame and full residue identities before reusing a contact prior."""
    from .residue_contacts import contact_library

    protein = ContactReceptor.read(receptor, profile["alignment_chain"])
    if "contacts_sha256" not in profile:
        return protein, {}
    file = path / "contacts.json"
    if digest(file) != profile["contacts_sha256"]:
        raise ValueError("Modified template contacts")
    data = json.loads(file.read_text())
    sources = [t["source_id"] for t in profile["templates"] if t["kind"] == "complex"]
    if (data["format"] != 1 or data["channels"] != list(CHANNELS)
            or tuple(data.get("sequence", protein.sequence)) != protein.sequence
            or data["residues"] != [asdict(r) for r in protein.residues]
            or [t["source_id"] for t in data["templates"]] != sources):
        raise ValueError("Template contact metadata disagree with the prepared pocket")
    return protein, contact_library(protein, data["templates"])


def pocket_contents(directory, args):
    """Store explicit template coordinates and chemical graphs without pickling objects."""
    receptor, args.chain = receptor_input(args.receptor, directory, args.chain)
    args.receptor = receptor
    center = np.asarray(pocket_center(receptor, args.chain, args.center, args.cocrystal_instance,
                                     args.site_residues), dtype=float)
    size = np.asarray(args.size, dtype=float)
    if not np.isfinite([center, size]).all() or min(size) <= 0:
        raise ValueError("Expected a finite center and positive box widths")
    anchor = trace(receptor, args.chain, center)
    target = directory / "receptor.cif"
    if receptor.resolve() != target.resolve():
        shutil.copyfile(receptor, target)
    protein = ContactReceptor.read(target, anchor[0])
    contact_sequence = protein.sequence
    records, identifiers = [], set()
    for i, (mol, points, note) in enumerate(sources(args, anchor, center, contact_sequence), 1):
        check_geometry(mol, points, center)
        name = note["source_id"].casefold()
        if name in identifiers:
            raise ValueError(f"Duplicate template identifier {name}")
        identifiers.add(name)
        path = directory / f"template-{i}.mol"
        # MOL stores the graph. Use the unrounded positions in the manifest when scoring.
        Chem.MolToMolFile(place(mol, points), str(path))
        restored = Chem.MolFromMolFile(str(path), removeHs=False)
        if restored is None or graph_key(restored) != graph_key(mol):
            raise ValueError(f"Could not preserve the molecular graph of {name}")
        if Chem.MolToSmiles(restored, isomericSmiles=False) != Chem.MolToSmiles(mol, isomericSmiles=False):
            raise ValueError(f"Could not preserve bond orders or charges for {name}")
        if not np.allclose(restored.GetConformer().GetPositions(), points, atol=.0001, rtol=0):
            raise ValueError(f"Template atom order changed for {name}")
        records.append(dict(**note, sha256=digest(path), coordinates_A=points.tolist()))
    if not records:
        raise ValueError("Supply a co-crystal with --template or an aligned molecule with --bound")
    contact_digest = write_contacts(directory, protein, records)
    report = dict(format=1, contacts_sha256=contact_digest, center=center.tolist(), size=size.tolist(), label_chain=args.chain,
                  alignment_chain=anchor[0], receptor_sha256=digest(target), templates=records)
    if getattr(args, "calibrate", False):
        from .history import exporter
        from .refine.calibration import calibrate
        report.update(calibrate(directory, args, records, exporter(args.archive_binary)))
    (directory / "pocket.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def prepare(args):
    out = args.out_dir
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix="fixed-dock-templates-", dir=out.parent) as tmp:
        folder = Path(tmp) / "pocket"
        folder.mkdir()
        info = pocket_contents(folder, args)
        if out.exists():
            raise FileExistsError(out)
        folder.rename(out)
    print(f"Prepared {len(info['templates'])} templates for {out}")
    if "redocked" in info:
        print(f"Saved native alternatives for {info['redocked']} of {len(info['templates'])} templates")
    return 0


def load_pocket(path):
    info = json.loads((path / "pocket.json").read_text())
    rec = path / "receptor.cif"
    if info["format"] != 1 or digest(rec) != info["receptor_sha256"]:
        raise ValueError("Unexpected pocket format or modified receptor")
    chain = info.get("label_chain")
    if chain is not None and (not isinstance(chain, str) or not chain.strip()):
        raise ValueError("Expected a chain label or null")
    for field in ("center", "size"):
        values = info.get(field)
        if (not isinstance(values, list) or len(values) != 3
                or any(type(x) not in (int, float) or not np.isfinite(x) for x in values)
                or (field == "size" and min(values) <= 0)):
            raise ValueError(f"Invalid pocket {field}")
    templates = []
    for i, record in enumerate(info["templates"], 1):
        graph = path / f"template-{i}.mol"
        if digest(graph) != record["sha256"]:
            raise ValueError(f"Modified template {i}")
        mol = Chem.MolFromMolFile(str(graph), removeHs=False)
        if mol is None:
            raise ValueError(f"Cannot read template {i}")
        xyz = np.asarray(record["coordinates_A"], float)
        check_geometry(mol, xyz, np.asarray(info["center"], float))
        if not np.allclose(mol.GetConformer().GetPositions(), xyz, atol=.0001, rtol=0):
            raise ValueError(f"Coordinate mismatch for template {i}")
        templates.append(HistoryTemplate(record["source_id"], mol, xyz, record["ca_rmsd_A"]))
    if not templates:
        raise ValueError("Missing pocket templates")
    return rec, info, templates
