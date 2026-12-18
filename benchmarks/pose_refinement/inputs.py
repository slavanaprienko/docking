"""Verified fold membership, frozen case pools, and training-only references."""

from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np

FILES = ("receptor.cif", "ligand.cif", "coordinates.npz", "poses.npz")
SCHEMA = "fixed-dock/pose-refinement-case/v1"
LABEL_SCHEMA = "fixed-dock/pose-refinement-rmsd/v1"
MAX_POSES = 1152
MAX_HEAVY = 256


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    value = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(value)


def fold_rows(manifest, fold, selected=()):
    """Return requested rows in original manifest order after validating group purges."""
    if fold not in range(5):
        raise ValueError("Expected one of five development folds")
    rows = read(manifest)["items"]
    by_key = {}
    for row in rows:
        name = row["directory"]
        if (not re.fullmatch(r"[0-9A-Z]{4}_[A-Z0-9]{1,5}", name)
                or name != f"{row['entry']}_{row['component']}" or name in by_key
                or row["fold"] not in range(5) or row["fold"] in row["train_folds"]
                or any(f not in range(5) for f in row["train_folds"])
                or len(set(row["train_folds"])) != len(row["train_folds"])):
            raise ValueError("Invalid development case or fold assignment")
        by_key[name] = row
    test = [row for row in rows if row["fold"] == fold]
    train = [row for row in rows if fold in row["train_folds"]]
    if not test or not train:
        raise ValueError("Expected a nonempty training and held-out fold")
    for field in ("graph", "component_id", "component"):
        overlap = {row[field] for row in train} & {row[field] for row in test}
        if overlap:
            raise ValueError(f"Training fold overlaps held-out {field}")
    if not selected:
        return train
    chosen = set(selected)
    if chosen - {row["directory"] for row in train} or len(chosen) != len(selected):
        raise ValueError("Requested cases must be distinct training members of the fold")
    return [row for row in train if row["directory"] in chosen]


def case_receipt(path, row, manifest_sha, *, producer=None):
    receipt = {"schema": SCHEMA, "case": row["directory"], "manifest": manifest_sha,
               "structure_sha256": row["structure_sha256"], "ccd_sha256": row["ccd_sha256"],
               "files": {name: digest(path / name) for name in FILES}}
    if producer is not None:
        receipt["producer"] = producer
    return receipt


@dataclass(frozen=True)
class Case:
    key: str
    receptor: Path
    ligand: Path
    names: tuple[str, ...]
    poses: np.ndarray
    energies: np.ndarray
    modes: np.ndarray
    reference: np.ndarray
    receipt: dict


def load_case(root, row, manifest_sha):
    """Open only a requested training case after checking its complete receipt."""
    folder = root / row["directory"]
    receipt = read(folder / "receipt.json")
    producer = receipt.get("producer")
    if (producer is not None and not isinstance(producer, dict)
            or receipt != case_receipt(folder, row, manifest_sha, producer=producer)):
        raise ValueError(f"Frozen inputs changed for {row['directory']}")
    with np.load(folder / "poses.npz", allow_pickle=False) as pool:
        names = pool["ccd_names"]
        poses = pool["poses_A"]
        energy = pool["native_energy"]
        modes = pool["baseline_indices"]
    n = row["heavy_atoms"]
    if (not 1 <= n <= MAX_HEAVY or names.dtype.kind != "U" or names.shape != (n,)
            or len(set(names)) != n or not all(names)
            or poses.dtype != np.float32 or poses.ndim != 3 or poses.shape[1:] != (n, 3)
            or not 1 <= len(poses) <= MAX_POSES or not np.isfinite(poses).all()
            or energy.dtype != np.float32 or energy.shape != (len(poses),)
            or not np.isfinite(energy).all() or modes.ndim != 1
            or modes.dtype.kind not in "iu" or not 1 <= len(modes) <= min(24, len(poses))
            or np.any(modes < 0) or np.any(modes >= len(poses))
            or len(np.unique(modes)) != len(modes)):
        raise ValueError(f"Malformed frozen native pose pool for {row['directory']}")
    with np.load(folder / "coordinates.npz", allow_pickle=False) as reference:
        if not np.array_equal(names, reference["ccd_names"]):
            raise ValueError("Reference atom names disagree with the native pose pool")
        primary = reference["primary_reference"]
        all_references = reference["references_A"]
        if (primary.ndim or primary.dtype.kind not in "iu" or all_references.ndim != 3
                or all_references.shape[1:] != (n, 3) or all_references.dtype.kind != "f"
                or not 0 <= primary < len(all_references)
                or not np.isfinite(all_references).all()):
            raise ValueError("Invalid deposited reference coordinates")
        xyz = all_references[int(primary)].astype(np.float64, copy=False)
    return Case(row["directory"], folder / "receptor.cif", folder / "ligand.cif",
                tuple(names.tolist()), poses, energy, modes, xyz, receipt)


def prepare_case(row, source, binary, output, manifest_sha):
    """Use the public archive exporter on data verified by the public manifest."""
    from benchmarks.pose_ranking import archive, dataset

    final = output / row["directory"]
    if final.exists():
        load_case(output, row, manifest_sha)
        return
    binary = binary.resolve(strict=True)
    producer = {"archive_binary_sha256": digest(binary), "seed": 1, "box_A": [20, 20, 20],
                "archive_source_sha256": digest(Path(archive.__file__)),
                "prepare_source_sha256": digest(Path(dataset.__file__))}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        temp = Path(directory)
        case = temp / row["directory"]
        case.mkdir()
        receptor, ligand, _, names, reference = dataset.inputs(row, source, case)
        shutil.copyfile(ligand, case / "ligand.cif")
        pool = dataset.predict(binary, receptor, case / "ligand.cif", row["center_A"],
                               [20] * 3, seed=1, timeout=180)
        if list(pool["ccd_names"]) != names:
            raise ValueError("Native archive atom order differs from registered CCD")
        arrays = {key: pool[key] for key in ("poses_A", "ccd_names", "native_energy", "baseline_indices")}
        np.savez_compressed(case / "poses.npz", **arrays)
        np.savez_compressed(case / "coordinates.npz", ccd_names=names, references_A=reference[None],
                            primary_reference=np.asarray(0, dtype=np.int64))
        if digest(binary) != producer["archive_binary_sha256"]:
            raise ValueError("Native archive binary changed during preparation")
        save(case / "receipt.json", case_receipt(case, row, manifest_sha, producer=producer))
        load_case(temp, row, manifest_sha)
        case.rename(final)


def graph(case):
    from benchmarks.run import read_ccd
    from fixed_dock.inputs import heavy_graph

    molecule = heavy_graph(read_ccd(case.ligand)[0])
    if tuple(a.GetProp("ccd_name") for a in molecule.GetAtoms()) != case.names:
        raise ValueError("Prepared CCD atom order differs from the frozen pose pool")
    return molecule


def label(case):
    """Regenerate archived fixed-frame labels using the public symmetry RMSD routine."""
    from benchmarks.pose_ranking import dataset

    return dataset.labels(graph(case), case.reference, case.poses)


def label_identity(case):
    return {"schema": LABEL_SCHEMA, "case": case.key, "inputs": case.receipt,
            "method": "RDKit CalcRMS, maxMatches=25000, symmetrizeConjugatedTerminalGroups=True"}


def write_labels(case, output):
    from rdkit import rdBase

    output.mkdir(parents=True, exist_ok=True)
    target = output / case.key
    if target.exists():
        load_labels(case, output)
        return
    with TemporaryDirectory(dir=output) as directory:
        stage = Path(directory) / "case"
        stage.mkdir()
        path = stage / "labels.npz"
        np.savez_compressed(path, rmsd_A=label(case))
        save(stage / "receipt.json", {"identity": label_identity(case), "rdkit": rdBase.rdkitVersion,
                                     "sha256": digest(path)})
        stage.rename(target)


def load_labels(case, directory):
    folder = directory / case.key
    path = folder / "labels.npz"
    receipt = read(folder / "receipt.json")
    if (receipt.get("identity") != label_identity(case) or receipt.get("sha256") != digest(path)
            or not isinstance(receipt.get("rdkit"), str)):
        raise ValueError("Rigid training RMSD cache does not match the frozen input case")
    with np.load(path, allow_pickle=False) as arrays:
        result = arrays["rmsd_A"]
    if (result.shape != (len(case.poses),) or result.dtype != np.float64
            or not np.isfinite(result).all() or np.any(result < 0)):
        raise ValueError("Malformed RMSD cache")
    return result, receipt
