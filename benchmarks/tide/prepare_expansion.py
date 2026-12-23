"""Qualify the frozen Tide expansion by independent local protein alignment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial.distance import cdist

from benchmarks.run import read_ccd
from docking.site import site_box


STANDARD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def download(data, name):
    path = data / name
    if path.is_file():
        return
    url = "https://files.rcsb.org/" + ("download/" if name.endswith(".gz") else "ligands/download/") + name
    tmp = path.with_suffix(path.suffix + ".partial")
    try:
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--retry-max-time", "90", "--max-time", "60", url, "-o", str(tmp)], check=True)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def structure(data, record):
    """Use the exact chain-A ligand copy selected by published validation metadata."""
    st = gemmi.read_structure(str(data / (record["entry"] + ".cif.gz")))
    chain = st[0]["A"]
    ideal = Chem.RemoveHs(read_ccd(data / (record["ccd"] + ".cif"))[0])
    protein = gemmi.Chain("A")
    ca, points = {}, None
    selected = [res for res in chain if res.name == record["ccd"] and res.subchain == record["asym"]
                and str(res.seqid.num) == str(record["auth_seq"])]
    if len(selected) != 1:
        raise ValueError("validation ligand instance does not match coordinates")
    ligand = selected[0]
    for connection in st.connections:
        if connection.type == gemmi.ConnectionType.Covale and any(
            partner.chain_name == "A" and partner.res_id.name == ligand.name and partner.res_id.seqid == ligand.seqid
            for partner in (connection.partner1, connection.partner2)
        ):
            raise ValueError("covalently connected ligand")
    for residue in chain:
        copy = residue.clone()
        for index in reversed(range(len(copy))):
            atom = copy[index]
            if atom.altloc not in ("\0", "A") or atom.occ <= 0 or atom.element.is_hydrogen:
                del copy[index]
            else:
                atom.altloc = "\0"
        if residue.name == ligand.name and residue.subchain == ligand.subchain and residue.seqid == ligand.seqid:
            atoms = {a.name: a for a in copy}
            match = [atoms.get(a.GetProp("ccd_name")) for a in ideal.GetAtoms()]
            if all(a and a.element.atomic_number == i.GetAtomicNum() for a, i in zip(match, ideal.GetAtoms())):
                points = np.array([list(a.pos) for a in match])
        if copy.name in STANDARD and len(copy):
            protein.add_residue(copy)
            if copy.get_ca():
                ca[str(copy.seqid), copy.name] = list(copy.get_ca().pos)
    if points is None or not np.isfinite(points).all():
        raise ValueError("incomplete ligand")
    if Chem.MolToSmiles(ideal) != record["graph"] or len(Chem.GetMolFrags(ideal)) != 1:
        raise ValueError("CCD graph disagreement")
    return protein, ca, ideal, points


def transform(ca, cb, site, observed):
    keys = sorted(ca.keys() & cb.keys())
    u, v = (np.array([mapping[key] for key in keys]).reshape(-1, 3) for mapping in (ca, cb))
    near = cdist(u, site).min(1) <= 10
    u, v = u[near], v[near]
    if len(u) < 8:
        raise ValueError("insufficient shared CA")
    left, _, right = np.linalg.svd((v - v.mean(0)).T @ (u - u.mean(0)))
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    rotation = left @ right
    shift = u.mean(0) - v.mean(0) @ rotation
    fit = float(np.sqrt(np.mean(np.sum((v @ rotation + shift - u) ** 2, axis=1))))
    truth = observed @ rotation + shift
    gap = float(np.linalg.norm(truth.mean(0) - site.mean(0)))
    if not (fit <= 2 and gap <= 6):
        raise ValueError("protein fit" if fit > 2 else "site separation")
    return truth, len(u), fit, gap


def place(mol, points, path):
    copy = Chem.Mol(mol)
    for index, xyz in enumerate(points):
        copy.GetConformer().SetAtomPosition(index, xyz)
    Chem.MolToMolFile(copy, str(path))


def prepare(row, data, inputs, answers):
    a, ca, marker, site = structure(data, row["donor"])
    _, cb, query, observed = structure(data, row["query"])
    if row["donor"]["ccd"] == row["query"]["ccd"] or Chem.MolToSmiles(marker) == Chem.MolToSmiles(query):
        raise ValueError("site and query graphs match")
    truth, n, fit, gap = transform(ca, cb, site, observed)
    inputs.mkdir(parents=True)
    answers.mkdir(parents=True)
    st = gemmi.Structure()
    st.add_model(gemmi.Model("1"))
    st[0].add_chain(a)
    st.write_minimal_pdb(str(inputs / "protein.pdb"))
    place(marker, site, inputs / "site.sdf")
    Chem.MolToMolFile(query, str(inputs / "query.sdf"))
    (inputs / "box.json").write_text(json.dumps(site_box(inputs / "site.sdf")))
    place(query, truth, answers / "truth.sdf")
    return dict(shared_ca=n, fit_A=round(fit, 4), centroid_gap_A=round(gap, 4))


def manifest(root):
    with (root / "manifest.sha256").open("w") as stream:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name != "manifest.sha256":
                with path.open("rb") as data:
                    digest = hashlib.file_digest(data, "sha256").hexdigest()
                print(f"{digest}  {path.relative_to(root)}", file=stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", type=Path, required=True, help="Frozen metadata candidate-roster.json")
    parser.add_argument("--data", type=Path, required=True, help="Local raw structures and CCD cache")
    parser.add_argument("--output", type=Path, required=True, help="Independent prepared inputs and roster")
    parser.add_argument("--answers", type=Path, required=True, help="Separate verifier-only answer directory")
    parser.add_argument("--fetch", action="store_true", help="Download only frozen roster entries and CCDs from RCSB")
    args = parser.parse_args(argv)
    output, answers = args.output.resolve(), args.answers.resolve()
    if output.exists() or answers.exists() or output in answers.parents or answers in output.parents:
        parser.error("Choose distinct new input and verifier-only answer directories")
    rows = json.loads(args.roster.read_text())
    if len({row["key"] for row in rows}) != len(rows):
        parser.error("Duplicate candidate keys")
    files = {name for row in rows for record in (row["donor"], row["query"])
             for name in (record["entry"] + ".cif.gz", record["ccd"] + ".cif")}
    args.data.mkdir(parents=True, exist_ok=True)
    if args.fetch:
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [(name, pool.submit(download, args.data, name)) for name in sorted(files)]
            for name, job in jobs:
                try:
                    job.result()
                except (OSError, subprocess.CalledProcessError) as exc:
                    print(name, repr(exc), flush=True)
    output.mkdir(parents=True)
    answers.mkdir(parents=True)
    accepted, ledger = [], []
    for row in rows:
        key = row["key"]
        try:
            with tempfile.TemporaryDirectory(dir=output) as temporary:
                root = Path(temporary)
                details = prepare(row, args.data, root / "input", root / "answer")
                target = output / "inputs" / key
                target.parent.mkdir(exist_ok=True)
                (root / "input").rename(target)
                shutil.copytree(root / "answer", answers / key)
            status = "included"
            accepted.append(dict(target=key, status=status, group=row["target"]))
        except (ValueError, RuntimeError, KeyError, OSError, np.linalg.LinAlgError) as exc:
            status, details = str(exc), {}
        ledger.append(dict(target=key, accession=row["target"], donor=row["donor"]["entry"], query=row["query"]["entry"], status=status, **details))
        print(key, status, flush=True)
    with (output / "roster.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("target", "status", "group"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(accepted)
    (answers / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")
    (answers / "candidate-roster.sha256").write_text(hashlib.sha256(args.roster.read_bytes()).hexdigest() + "\n")
    manifest(output)
    manifest(answers)
    print(f"Qualified {len(accepted)} of {len(rows)} frozen candidates")


if __name__ == "__main__":
    main()
