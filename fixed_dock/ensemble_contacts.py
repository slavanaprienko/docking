"""Validate the pose, atom, and receptor mappings in a saved ensemble."""

from collections import Counter
import csv
from hashlib import file_digest
from io import TextIOWrapper
from itertools import zip_longest
import json

import numpy as np
from rdkit import Chem


SCHEMA = "fixed-dock-ensemble-v1"
FIELDS = ("index", "id", "rank", "source", "source_model", "receptor", "label_chain", "pose_sha256")
CCD_NAMES = "fixed_dock_ccd_atom_names"


def atom_names(value, count):
    if (not isinstance(value, list) or not count or len(value) != count
            or any(not isinstance(name, str) or not name or name.strip() != name or not name.isprintable()
                   for name in value) or len(set(value)) != count):
        raise ValueError("Invalid ensemble CCD atom names or count")
    return value


def _file(root, name):
    path = root / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Expected {name} as a regular file inside the ensemble directory")
    return path


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _verify(stream, expected, filename):
    if not _sha(expected) or file_digest(stream, "sha256").hexdigest() != expected:
        raise ValueError(f"Ensemble SHA-256 mismatch for {filename}")
    stream.seek(0)


def _integer(value, name, lower, upper=None):
    if type(value) is not int or value < lower or (upper is not None and value > upper):
        raise ValueError(f"Invalid ensemble {name}")
    return value


def _objects(entries):
    result = {}
    for key, value in entries:
        if key in result:
            raise ValueError(f"Duplicate ensemble manifest field {key!r}")
        result[key] = value
    return result


def load_ensemble(directory):
    """Verify the manifest, receptor copies, and TSV and return ordered metadata."""
    root = directory.resolve()
    info = json.loads(_file(root, "ensemble.json").read_text(encoding="utf-8"), object_pairs_hook=_objects)
    if (not isinstance(info, dict) or info.get("schema") != SCHEMA
            or not {"ensemble_sdf_sha256", "ensemble_tsv_sha256", "ligands"} <= info.keys()):
        raise ValueError("Regenerate this ensemble with the current fixed_dock.ensemble to save checksums and atom names")
    if info.get("coordinate_frame") != "source_receptor" or info.get("method") not in ("consensus", "roundrobin"):
        raise ValueError("Invalid ensemble method or coordinate frame")
    requested = _integer(info["requested"], "ligand count", 1)
    modes = _integer(info["modes"], "mode limit", 1, 24)
    ranked = _integer(info["ranked"], "ranked ligand count", 0, requested)
    if not isinstance(info["sources"], list) or len(info["sources"]) < 2:
        raise ValueError("Expected at least two ensemble receptor sources")
    sources = {}
    for number, source in enumerate(info["sources"], 1):
        _integer(source["source"], "source number", number, number)
        name = f"receptors/receptor-{number}.cif"
        if source["receptor"] != name:
            raise ValueError(f"Invalid ensemble receptor path for source {number}")
        chain = source["label_chain"]
        if chain is not None and (not isinstance(chain, str) or chain.strip() != chain or not chain):
            raise ValueError(f"Invalid ensemble label chain for source {number}")
        receptor = _file(root, name)
        with receptor.open("rb") as stream:
            _verify(stream, source["receptor_sha256"], name)
        sources[number] = (source, receptor)

    ligands = {}
    if not isinstance(info["ligands"], list) or len(info["ligands"]) != ranked:
        raise ValueError("Inconsistent ensemble ligand records")
    for ligand in info["ligands"]:
        index = _integer(ligand["index"], "ligand index", 1, requested)
        count = _integer(ligand["heavy_atoms"], "heavy atom count", 1)
        if index in ligands or not isinstance(ligand["id"], str):
            raise ValueError("Invalid or repeated ensemble ligand record")
        atom_names(ligand["ccd_atom_names"], count)
        ligands[index] = ligand

    missing = set()
    if not isinstance(info["missing"], list):
        raise ValueError("Invalid ensemble missing-source records")
    for item in info["missing"]:
        index = _integer(item["index"], "missing ligand index", 1, requested)
        number = _integer(item["source"], "missing source number", 1, len(sources))
        if (index, number) in missing or not isinstance(item["status"], str) or item["status"] in ("", "docked"):
            raise ValueError("Invalid or repeated ensemble missing-source record")
        missing.add((index, number))
    absent = Counter(index for index, _ in missing if index not in ligands)
    if len(ligands) + len(absent) != requested or any(count != len(sources) for count in absent.values()):
        raise ValueError("The ensemble manifest does not account for all requested ligands")

    tsv = _file(root, "ensemble.tsv")
    with tsv.open("rb") as stream:
        _verify(stream, info["ensemble_tsv_sha256"], tsv.name)
        with TextIOWrapper(stream, encoding="utf-8", newline="") as text:
            table = csv.DictReader(text, delimiter="\t", strict=True)
            if any((table.fieldnames or []).count(field) != 1 for field in FIELDS):
                raise ValueError("Incomplete or duplicate ensemble.tsv columns")
            entries = [_record(row, modes, sources, ligands, missing) for row in table]
    _integer(info["poses"], "pose count", len(entries), len(entries))
    if {row["index"] for row in entries} != ligands.keys():
        raise ValueError("Ensemble TSV and manifest contain different ligand indices")
    previous_index, previous_rank = 0, 0
    models, hashes = set(), {}
    for row in entries:
        index, rank, number, model = (row[key] for key in ("index", "rank", "source", "source_model"))
        if index < previous_index or rank != (previous_rank + 1 if index == previous_index else 1):
            raise ValueError("Expected sorted ensemble indices and contiguous ranks for each ligand")
        if (index, number, model) in models:
            raise ValueError("Repeated source model in ensemble.tsv")
        models.add((index, number, model))
        if hashes.setdefault((index, number), row["pose_sha256"]) != row["pose_sha256"]:
            raise ValueError("Inconsistent original pose hash in ensemble.tsv")
        previous_index, previous_rank = index, rank
    return info, sources, ligands, entries, _file(root, "ensemble.sdf")


def _record(row, modes, sources, ligands, missing):
    if None in row or any(row[name] is None for name in FIELDS):
        raise ValueError("Incomplete or malformed ensemble.tsv row")
    result = {key: row[key] for key in FIELDS}
    for name in ("index", "rank", "source", "source_model"):
        result[name] = int(row[name])
        if str(result[name]) != row[name] or result[name] < 1:
            raise ValueError(f"Invalid {name} in ensemble.tsv")
    index, source = result["index"], result["source"]
    if (index not in ligands or source not in sources or (index, source) in missing
            or max(result["rank"], result["source_model"]) > modes):
        raise ValueError("Invalid index, source, or rank in ensemble.tsv")
    mapping = sources[source][0]
    if (row["id"] != ligands[index]["id"] or row["receptor"] != mapping["receptor"]
            or row["label_chain"] != (mapping["label_chain"] or "") or not _sha(row["pose_sha256"])):
        raise ValueError("An ensemble TSV pose disagrees with the manifest mapping")
    return result


def ensemble_poses(sdf, checksum, entries, ligands):
    """Stream all poses in TSV order, checking each mapping and restoring CCD names."""
    with sdf.open("rb") as stream:
        _verify(stream, checksum, sdf.name)
        molecules = Chem.ForwardSDMolSupplier(stream, sanitize=True, removeHs=False, strictParsing=True)
        for row, mol in zip_longest(entries, molecules):
            if row is None or mol is None:
                raise ValueError("The ensemble SDF has an invalid pose or a different number of records than the TSV")
            for name in FIELDS:
                prop = f"fixed_dock_{name}"
                expected = json.dumps(row[name], ensure_ascii=True) if name == "id" else str(row[name])
                if not mol.HasProp(prop) or mol.GetProp(prop) != expected:
                    raise ValueError(f"Ensemble SDF property {prop} does not match the TSV")
            ligand = ligands[row["index"]]
            if not mol.HasProp(CCD_NAMES):
                raise ValueError("Regenerate the ensemble to save original CCD atom names")
            names = atom_names(json.loads(mol.GetProp(CCD_NAMES)), mol.GetNumAtoms())
            if (names != ligand["ccd_atom_names"] or len(names) != ligand["heavy_atoms"]
                    or any(atom.GetAtomicNum() <= 1 for atom in mol.GetAtoms()) or mol.GetNumConformers() != 1
                    or not np.isfinite(mol.GetConformer().GetPositions()).all()):
                raise ValueError("Ensemble SDF atom identities or coordinates do not match the pose record")
            for atom, name in zip(mol.GetAtoms(), names, strict=True):
                atom.SetProp("ccd_name", name)
            yield row, mol
