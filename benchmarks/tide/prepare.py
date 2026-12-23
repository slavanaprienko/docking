"""Freeze the input and evaluator trees separately. Run from the repository root."""
from pathlib import Path
import collections
import csv
import hashlib
import json

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial.distance import cdist

from benchmarks.run import read_ccd
from fixed_dock.site import site_box

here = Path(__file__).parent
root = Path("build/tide")
data = root / "data"
standard = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def structure(entry, component):
    chain = gemmi.read_structure(str(data / (entry + ".cif.gz")))[0]["A"]
    ideal = Chem.RemoveHs(read_ccd(data / (component + ".cif"))[0])
    protein = gemmi.Chain("A")
    ca, points = {}, []
    for residue in chain:
        copy = residue.clone()
        for i in reversed(range(len(copy))):
            a = copy[i]
            if a.altloc not in ("\0", "A") or a.occ <= 0 or a.element.is_hydrogen:
                del copy[i]
            else:
                a.altloc = "\0"
        if copy.name == component and not points:
            atoms = {a.name: a for a in copy}
            match = [atoms.get(a.GetProp("ccd_name")) for a in ideal.GetAtoms()]
            if all(a and a.element.atomic_number == i.GetAtomicNum() for a, i in zip(match, ideal.GetAtoms())):
                points = [list(a.pos) for a in match]
        if copy.name in standard and len(copy):
            protein.add_residue(copy)
            if copy.get_ca():
                ca[str(copy.seqid), copy.name] = list(copy.get_ca().pos)
    if not points:
        raise ValueError("incomplete ligand " + entry)
    return protein, ca, ideal, np.array(points)


def place(mol, points, path):
    m = Chem.Mol(mol)
    for i, xyz in enumerate(points):
        m.GetConformer().SetAtomPosition(i, xyz)
    Chem.MolToMolFile(m, str(path))


def prepare(row):
    a, ca, marker, x = structure(row["receptor"], row["site"])
    _, cb, query, y = structure(row["query"], row["ligand"])
    if Chem.MolToSmiles(marker) == Chem.MolToSmiles(query) or len(Chem.GetMolFrags(query)) != 1:
        raise ValueError("graph")
    keys = sorted(ca.keys() & cb.keys())
    u, v = (np.array([m[k] for k in keys]).reshape(-1, 3) for m in (ca, cb))
    near = cdist(u, x).min(1) <= 10
    u, v = u[near], v[near]
    if len(u) < 8:
        raise ValueError("insufficient shared CA")
    left, _, right = np.linalg.svd((v-v.mean(0)).T @ (u-u.mean(0)))
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    rot = left @ right
    shift = u.mean(0) - v.mean(0) @ rot
    fit = np.sqrt(np.mean(np.sum((v @ rot + shift - u)**2, axis=1)))
    truth = y @ rot + shift
    gap = np.linalg.norm(truth.mean(0) - x.mean(0))
    if not (fit <= 2 and gap <= 6):
        raise ValueError("protein fit" if fit > 2 else "site separation")
    inputs, refs = [root / part / row["target"] for part in ("inputs", "answers")]
    for path in (inputs, refs):
        path.mkdir(exist_ok=True, parents=True)
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    st[0].add_chain(a)
    st.write_minimal_pdb(str(inputs / "protein.pdb"))
    place(marker, x, inputs / "site.sdf")
    Chem.MolToMolFile(query, str(inputs / "query.sdf"))
    place(query, truth, refs / "truth.sdf")
    (inputs / "box.json").write_text(json.dumps(site_box(inputs / "site.sdf")))
    return len(u), round(float(fit), 4), round(float(gap), 4)


if __name__ == "__main__":
    blocked = {x["entry"].upper() for x in json.load(open("benchmarks/pose_ranking/development.json"))["items"]}
    blocked.update(r["pdb"].upper() for r in csv.DictReader(open("benchmarks/pose_refinement/physics/training.csv")))
    blocked.update(r["case"][:4] for r in csv.DictReader(open("benchmarks/independent/outcomes.csv")))
    counts = collections.Counter()
    with (here / "ledger.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["target", "status", "shared_ca", "fit_A", "centroid_gap_A"])
        for row in csv.DictReader((here / "candidates.csv").open()):
            try:
                if blocked.intersection((row["receptor"], row["query"])):
                    raise ValueError("overlap")
                details = prepare(row)
                status = "included"
            except ValueError as exc:
                status, details = str(exc), [""] * 3
            counts[status] += 1
            out.writerow([row["target"], status, *details])
    print(counts)
    with (here / "manifest.sha256").open("w") as f:
        for part in ("data", "inputs", "answers"):
            for path in sorted((root / part).rglob("*")):
                if path.is_file():
                    print(hashlib.sha256(path.read_bytes()).hexdigest(), " " + str(path.relative_to(root)), file=f)
