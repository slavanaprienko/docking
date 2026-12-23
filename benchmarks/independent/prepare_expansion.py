"""Prepare additional PoseX-CD independent-site inputs from the pinned archives."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from docking.site import site_box


def alpha(model):
    result = {}
    for chain in model:
        for residue in chain:
            atoms = [atom for atom in residue if atom.name == "CA" and atom.element.name == "C"]
            if atoms:
                result[chain.name, str(residue.seqid), residue.name] = list(max(atoms, key=lambda atom: atom.occ).pos)
    return result


def fit(src, dst):
    common = sorted(src.keys() & dst.keys())
    if len(common) < 12 or len(common) < 0.9 * len(dst):
        return None
    x, y = (np.array([values[key] for key in common]) for values in (src, dst))
    left, _, right = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    rotation = left @ np.diag([1, 1, np.linalg.det(left @ right)]) @ right
    shift = y.mean(0) - x.mean(0) @ rotation
    error = float(np.sqrt(np.mean(np.sum((x @ rotation + shift - y) ** 2, axis=1))))
    if np.isfinite(error) and error <= 0.25:
        return error, rotation, shift
    return None


def pocket(raw, pdb):
    """Apply the original PoseX-CD Human 463 receptor-only site selection."""
    model = gemmi.make_structure_from_block(gemmi.cif.read_string(raw).sole_block())[0]
    protein = gemmi.read_pdb_string(pdb)[0]
    coords = np.array([list(atom.pos) for chain in protein for residue in chain if residue.het_flag == "A"
                       for atom in residue.first_conformer() if not atom.is_hydrogen()])
    tree = cKDTree(coords)
    transform = fit(alpha(model), alpha(protein))
    scope, source = "assembly", None
    if transform is None:
        def chain_map(chain):
            return {key[1:]: value for key, value in alpha([chain]).items()}
        matches = [(a.name, b.name, trial) for a in model for b in protein
                   if (trial := fit(chain_map(a), chain_map(b))) is not None]
        if not matches:
            raise ValueError("receptor frame")
        source, target, transform = min(matches, key=lambda item: (item[0] != item[1], item[2][0]))
        scope = f"{source}->{target}"
    error, rotation, shift = transform
    candidates = []
    for chain in model:
        if source is not None and chain.name != source:
            continue
        for residue in chain:
            if residue.entity_type != gemmi.EntityType.NonPolymer:
                continue
            atoms = [atom for atom in residue.first_conformer() if not atom.is_hydrogen() and atom.occ > 0]
            if len(atoms) < 6 or sum(atom.element.name == "C" for atom in atoms) < 3:
                continue
            points = np.array([list(atom.pos) for atom in atoms]) @ rotation + shift
            contacts = len({index for neighbors in tree.query_ball_point(points, 5.0) for index in neighbors})
            if contacts >= 8:
                candidates.append((contacts, residue.name, chain.name, str(residue.seqid), atoms))
    if not candidates:
        raise ValueError("no organic site")
    count, code, chain, number, atoms = max(candidates, key=lambda row: row[0])
    mol = Chem.RWMol()
    conformer = Chem.Conformer(len(atoms))
    for atom in atoms:
        index = mol.AddAtom(Chem.Atom(atom.element.atomic_number))
        conformer.SetAtomPosition(index, tuple(np.asarray(list(atom.pos)) @ rotation + shift))
    mol.AddConformer(conformer)
    mol.SetProp("_Name", "site")
    return dict(component=code, chain=chain, residue=number, contacts=count, fit_rmsd=error, scope=scope), Chem.MolToMolBlock(mol) + "$$$$\n"


def prepare(candidates, processed, raw, output, count):
    """Qualify in the frozen order, with reserves used only before any docking."""
    selected, ledger, sites = [], [], {}
    with zipfile.ZipFile(processed) as archive, zipfile.ZipFile(raw) as cif:
        for row in candidates:
            key, entry = row["key"], row["receptor_entry"]
            status = "reserve_not_needed"
            if len(selected) < count:
                try:
                    pdb = archive.read(row["members"]["protein"])
                    digest = hashlib.sha256(pdb).hexdigest()
                    if entry not in sites:
                        try:
                            info, sdf = pocket(cif.read(f"posex_cif/{entry}.cif"), pdb)
                        except (ValueError, RuntimeError, KeyError) as exc:
                            info, sdf = {"failure": str(exc)}, None
                        sites[entry] = (dict(info, protein_sha256=digest), sdf)
                    info, sdf = sites[entry]
                    if info["protein_sha256"] != digest:
                        raise ValueError("receptor changed")
                    if sdf is None:
                        raise ValueError(info["failure"])
                    if info["component"] == row["ligand"]:
                        raise ValueError("site component equals query CCD")
                    start = archive.read(row["members"]["start"])
                    mol = Chem.MolFromMolBlock(start.decode().split("$$$$", 1)[0])
                    if mol is None or mol.GetNumConformers() != 1 or not np.isfinite(mol.GetConformer().GetPositions()).all():
                        raise ValueError("invalid independent start")
                    folder = output / "inputs" / key
                    folder.mkdir(parents=True)
                    (folder / "protein.pdb").write_bytes(pdb)
                    (folder / "site.sdf").write_text(sdf)
                    (folder / "query.sdf").write_bytes(key.encode() + b"\n" + start.split(b"\n", 1)[1])
                    (folder / "box.json").write_text(json.dumps(site_box(folder / "site.sdf")))
                    selected.append(dict(target=key, status="included", cohort=row["cohort"], group=row["group"]))
                    status = "included"
                except (ValueError, RuntimeError, KeyError, OSError) as exc:
                    status = str(exc)
            ledger.append(dict(key=key, cohort=row["cohort"], status=status))
    return selected, ledger, {entry: info for entry, (info, _) in sites.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True, help="Pinned posex_set.zip")
    parser.add_argument("--raw", type=Path, required=True, help="Pinned posex_cif.zip")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=463)
    args = parser.parse_args(argv)
    if args.count < 1 or args.output.exists():
        parser.error("Choose a positive case count and a new output directory")
    expected = {args.processed: "66e2314ddcd9eea769a8fb000ffe21be5d6bbf799eb3ebe288ad657490eae186",
                args.raw: "9fab878c2c972825b149e0ee88596f07cacc78bd540b654259ae124d97d7dcc6"}
    for path, digest in expected.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                parser.error(f"Unexpected archive hash: {path}")
    args.output.mkdir(parents=True)
    rows, ledger, sites = prepare(json.loads(args.candidates.read_text()), args.processed, args.raw, args.output, args.count)
    for name, data in (("roster.json", rows), ("ledger.json", ledger), ("sites.json", sites)):
        (args.output / name).write_text(json.dumps(data, indent=2) + "\n")
    with (args.output / "roster.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("target", "status", "cohort", "group"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Qualified {len(rows)} of the requested {args.count} independent cross-docks")


if __name__ == "__main__":
    main()
