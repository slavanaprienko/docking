"""Prepare reference poses and native alternatives once per earlier ligand."""

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.ligand_preparation import write_ccd
from benchmarks.pose_ranking.archive import predict
from benchmarks.run import read_ccd_block
from fixed_dock.inputs import Record, heavy_graph, prepare_record, receptor_input
from fixed_dock.templates import digest, load_pocket


def _names(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    mol = heavy_graph(read_ccd_block(block, path.name)[0])
    return tuple(a.GetProp("ccd_name") for a in mol.GetAtoms()), mol


@contextmanager
def _source(directory, args, row, index):
    """Expose the deposited CCD and receptor in their original frame."""
    with TemporaryDirectory(dir=directory) as tmp:
        scratch = Path(tmp)
        if row["kind"] == "complex":
            structure, chain, _, component = args.template[index - 1]
            if digest(Path(structure)) != row["structure_sha256"] or digest(Path(component)) != row["ccd_sha256"]:
                raise ValueError("Changed co-crystal input during calibration")
            receptor, label = receptor_input(Path(structure), scratch, chain)
            if label != row["protein_chain"]:
                raise ValueError("Changed co-crystal chain during calibration")
            block = gemmi.cif.read(str(component)).sole_block()
            path, _ = prepare_record(Record(block.name, block), scratch, index, False)
            rotation, shift = np.asarray(row["rotation"]), np.asarray(row["shift"])
        else:
            # An aligned SDF has no separate protein or ideal CCD. Use the
            # supplied internal conformation, redocked into the target receptor.
            receptor, label = directory / "receptor.cif", args.chain
            mol = Chem.MolFromMolFile(str(directory / f"template-{index}.mol"), removeHs=False)
            if mol is None:
                raise ValueError("Cannot read aligned calibration molecule")
            path = write_ccd(Chem.AddHs(mol, addCoords=True), scratch, index)
            rotation, shift = np.eye(3), np.zeros(3)
        ccd = directory / f"reference-{index}.cif"
        path.rename(ccd)
        yield ccd, receptor, label, rotation, shift


def calibrate(directory, args, records, binary):
    """Save alternatives without using any query structures or measured activities."""
    entries = []
    for index, row in enumerate(records, 1):
        with _source(directory, args, row, index) as (ccd, receptor, chain, rotation, shift):
            names, _ = _names(ccd)
            observed = np.asarray(row["coordinates_A"], float)
            if observed.shape != (len(names), 3):
                raise ValueError("Reference atom count disagrees with the observed pose")
            center = ((observed - shift) @ rotation.T).mean(axis=0).round(6).tolist()
            details = dict(source_id=row["source_id"], atom_names=names, ccd_sha256=digest(ccd),
                           receptor_sha256=digest(receptor), center_A=center, alternatives=None)
            try:
                raw = predict(binary, receptor, ccd, center, [20.] * 3, chain=chain or "",
                              seed=1, threads=args.threads, timeout=args.timeout)
            except subprocess.TimeoutExpired:
                details["status"] = "timeout"
            except RuntimeError:
                details["status"] = "search_failed"
            else:
                if tuple(raw["ccd_names"]) != names:
                    raise ValueError("Reference redocking changed the order of the atoms")
                ids = raw["baseline_indices"][:9]
                details["status"] = "insufficient_poses"
                if len(ids) >= 2:
                    poses = raw["poses_A"][ids].astype(float) @ rotation + shift
                    details.update(status="ok", alternatives=poses.tolist())
            entries.append(details)
    data = dict(format="fixed-dock-calibration-v1", records=entries,
                archive_sha256=digest(binary), seed=1, size_A=[20.] * 3, threads=args.threads)
    path = directory / "calibration.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return dict(calibration_sha256=digest(path),
                redocked=sum(e["status"] == "ok" for e in entries))


def _same_order(a, b):
    # The files can differ in explicit hydrogen and stereochemical annotations.
    if a.GetNumAtoms() != b.GetNumAtoms() or a.GetNumBonds() != b.GetNumBonds():
        return False
    for x, y in zip(a.GetAtoms(), b.GetAtoms(), strict=True):
        if x.GetAtomicNum() != y.GetAtomicNum() or x.GetFormalCharge() != y.GetFormalCharge():
            return False
    for bond in a.GetBonds():
        match = b.GetBondBetweenAtoms(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        if match is None or bond.GetBondType() != match.GetBondType():
            return False
    return True


def load(path):
    """Read a pocket prepared by `fixed_dock.history prepare`.

    Older pockets retain shape and shared-core matching. The optional
    calibration adds chemical assignment and local fitting.
    """
    path = Path(path)
    receptor, info, templates = load_pocket(path)
    examples = {}
    if "calibration_sha256" not in info:
        return receptor, info, templates, examples
    manifest = path / "calibration.json"
    if digest(manifest) != info["calibration_sha256"]:
        raise ValueError("Modified pocket calibration")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["format"] != "fixed-dock-calibration-v1" or len(data["records"]) != len(templates):
        raise ValueError("Unexpected calibration format or record count")
    for i, (row, template) in enumerate(zip(data["records"], templates, strict=True), 1):
        ccd = path / f"reference-{i}.cif"
        source = template.source_id
        if row["source_id"] != source or source in examples or digest(ccd) != row["ccd_sha256"]:
            raise ValueError(f"Modified calibration reference {i}")
        names, graph = _names(ccd)
        if tuple(row["atom_names"]) != names or not _same_order(graph, template.molecule):
            raise ValueError(f"Calibration atom order changed for reference {i}")
        poses = row["alternatives"]
        if row["status"] == "ok":
            poses = np.asarray(poses, float)
            if (poses.ndim != 3 or not 2 <= len(poses) <= 9
                    or poses.shape[1:] != (len(names), 3) or not np.isfinite(poses).all()):
                raise ValueError(f"Invalid calibrated alternatives for reference {i}")
        elif poses is not None or row["status"] not in {"timeout", "search_failed", "insufficient_poses"}:
            raise ValueError(f"Unexpected calibration status for reference {i}")
        examples[source] = dict(ccd=ccd, names=names, alternatives=poses)
    return receptor, info, templates, examples
