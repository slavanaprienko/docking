"""Rebuild training inputs from the frozen human redocking roster.

The training labels are the symmetry-corrected distances to the deposited
copy used to define the known site. Only the prepared receptor, ideal
component and rounded center go to the native search process.
"""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolAlign import CalcRMS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run import ATOM_FIELDS, METALS, place, read_ccd

if __package__:
    from .archive import predict
else:
    from archive import predict


def read_rows(block, prefix, fields):
    for row in block.find(prefix, list(fields)):
        yield [row.str(i) if row.has(i) else "" for i in range(len(fields))]


def inputs(row, data, temporary):
    entry, component = row["entry"], row["component"]
    if not re.fullmatch("[0-9][A-Z0-9]{3}", entry) or not re.fullmatch("[A-Z0-9]{1,5}", component):
        raise ValueError("Unexpected PDB or component identifier")
    key = f"{entry}_{component}"
    if key != row["directory"]:
        raise ValueError("Inconsistent development identifier")
    source = data / "structures" / f"{entry}.cif.gz"
    ligand = data / "components" / f"{component}.cif"
    structure = gzip.decompress(source.read_bytes())
    if sha256(structure).hexdigest() != row["structure_sha256"]:
        raise ValueError(f"{source} differs from the registered uncompressed mmCIF")
    if sha256(ligand.read_bytes()).hexdigest() != row["ccd_sha256"]:
        raise ValueError(f"{ligand} differs from the registered CCD")

    block = gemmi.cif.read_string(structure.decode("utf-8")).sole_block()
    kinds = dict(read_rows(block, "_entity_poly.", ("entity_id", "type")))
    if not kinds or any(kind.lower() != "polypeptide(l)" for kind in kinds.values()):
        raise ValueError(f"Unexpected polymer in {entry}")
    doc = gemmi.cif.Document()
    protein = doc.add_new_block(entry)
    protein.set_pair("_entry.id", entry)
    polymers = protein.init_loop("_entity_poly.", ("entity_id", "type"))
    for entity, kind in kinds.items():
        polymers.add_row([gemmi.cif.quote(entity), gemmi.cif.quote(kind)])
    sites = protein.init_loop("_atom_site.", ATOM_FIELDS)
    chain, number, insertion, alt = row["reference"]
    observed = {}
    for site in read_rows(block, "_atom_site.", ATOM_FIELDS):
        if site[12] != row["first_model"]:
            continue
        if site[3] == component and site[0] == "HETATM":
            if (site[4], site[14], site[15]) != (chain, number, insertion):
                continue
            if site[7] not in ("", alt) or site[1].upper() in ("H", "D") or float(site[11]) <= 0:
                continue
            if site[2] in observed:
                raise ValueError(f"Duplicate reference atom in {key}")
            observed[site[2]] = (site[1].upper(), tuple(map(float, site[8:11])))
        elif site[5] in kinds or (site[0] == "HETATM" and site[1].upper() in METALS):
            sites.add_row([gemmi.cif.quote(x) if x else "?" for x in site])

    options = Chem.RemoveHsParameters()
    options.removeIsotopes = True
    options.removeDefiningBondStereo = True
    graph = Chem.RemoveHs(read_ccd(ligand)[0], options)
    names = [a.GetProp("ccd_name") for a in graph.GetAtoms()]
    elements = [a.GetSymbol().upper() for a in graph.GetAtoms()]
    if (len(names) != row["heavy_atoms"] or len(observed) != len(names)
            or any(observed.get(n, (None,))[0] != el for n, el in zip(names, elements, strict=True))):
        raise ValueError(f"Reference and CCD atoms differ for {key}")
    reference = np.array([observed[name][1] for name in names])
    center = [float(format(x, ".6f")) for x in reference.mean(axis=0)]
    if not np.isfinite(reference).all() or center != row["center_A"]:
        raise ValueError(f"Unexpected reference geometry for {key}")
    receptor = temporary / "receptor.cif"
    doc.write_file(str(receptor))
    return receptor, ligand, graph, names, reference


def labels(graph, reference, poses):
    """Compare in the receptor coordinate frame without fitting a transform."""
    target = place(graph, reference)
    probe = Chem.Mol(target)
    conf = probe.GetConformer()
    rmsd = np.empty(len(poses))
    for i, xyz in enumerate(poses):
        if hasattr(conf, "SetPositions"):
            conf.SetPositions(np.asarray(xyz, dtype=np.float64, order="C"))
        else:
            for j, point in enumerate(xyz):
                conf.SetAtomPosition(j, tuple(map(float, point)))
        rmsd[i] = CalcRMS(probe, target, maxMatches=25_000, symmetrizeConjugatedTerminalGroups=True)
    if not np.isfinite(rmsd).all():
        raise ValueError("Nonfinite training label")
    return rmsd


def generate(row, data, binary, output):
    with TemporaryDirectory(dir=output) as folder:
        scratch = Path(folder)
        rec, lig, graph, names, ref = inputs(row, data, scratch)
        bank = predict(binary, rec, lig, row["center_A"], [20] * 3, training=True, timeout=180)
        if list(bank["ccd_names"]) != names:
            raise ValueError("Native atom order differs from the CCD")
        y = labels(graph, ref, bank["poses_A"])
        target = output / (row["directory"] + ".npz")
        tmp = scratch / "archive.npz"
        np.savez_compressed(tmp, native_energy=bank["native_energy"], features=bank["features"],
                            baseline_indices=bank["baseline_indices"], rmsd_A=y)
        # Link only the finished file. Refuse to replace an existing archive.
        target.hardlink_to(tmp)
        return len(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Root containing structures/ and components/")
    parser.add_argument("output", type=Path, help="Directory for training archives")
    parser.add_argument("--binary", required=True, type=Path, help="Built fixed-dock-pose-archive")
    parser.add_argument("--case", action="append", help="Select a registered PDB_CCD key, repeatable")
    args = parser.parse_args()
    rows = json.loads((HERE / "development.json").read_text(encoding="utf-8"))["items"]
    keys = {x["directory"] for x in rows}
    if args.case:
        if set(args.case) - keys:
            parser.error("Unknown development case")
        rows = [row for row in rows if row["directory"] in args.case]
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / (row["directory"] + ".npz")).exists() for row in rows):
        parser.error("Choose a fresh output directory or select only missing cases with --case")
    for i, row in enumerate(rows, 1):
        n = generate(row, args.data, args.binary, args.output)
        print(f"{i}/{len(rows)} {row['directory']} {n} distinct poses", flush=True)


if __name__ == "__main__":
    main()
