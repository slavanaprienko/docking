#!/usr/bin/env python3
"""Rank archived Fixed Dock poses with the experimental human-receptor selector.

Supply the prepared receptor mmCIF, the ligand CCD, and the scored pose mmCIF
from the fitted thorough run. The first nine native modes define the candidate
set. Output is JSON with the selected model ID and the ranked candidates.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

import gemmi
import numpy as np
from rdkit import Chem
from scipy.spatial import cKDTree

from run import fixed_poses, read_ccd, rows


HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "results/selectivity/frozen-pose-selector.json"
DEFAULT_TERMS = HERE.parent / "build/fixed-dock-pose-terms"
MAX_MODES = 9
GEOMETRY_FEATURES = (
    "clash_fraction", "contact_4A_fraction", "contact_5p5A_fraction", "mean_nearest_clipped_A",
    "polar_contact_fraction", "mean_pose_peer_rmsd_clipped_A",
)


@dataclass(frozen=True)
class Selector:
    features: tuple[str, ...]
    scale: np.ndarray
    coefficients: np.ndarray
    terms_binary_sha256: str | None

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        features = data["features"]
        if (not isinstance(features, list) or not features
                or any(not isinstance(name, str) or not name for name in features)
                or len(set(features)) != len(features)):
            raise ValueError("selector feature names must be unique, nonempty strings")
        scale = np.asarray(data["scale"], dtype=float)
        weights = np.asarray(data["scaled_coefficients"], dtype=float)
        if scale.shape != (len(features),) or weights.shape != scale.shape:
            raise ValueError("selector scales and coefficients must match the feature count")
        if not np.isfinite(scale).all() or not np.isfinite(weights).all() or (scale <= 0).any():
            raise ValueError("selector needs finite coefficients and positive finite scales")
        return cls(tuple(features), scale, weights, data.get("terms_binary_sha256"))

    def scores(self, names, matrix):
        if tuple(names) != self.features:
            raise ValueError("extracted feature names or order differ from the frozen selector")
        if matrix.ndim != 2 or matrix.shape[1] != len(self.features) or not np.isfinite(matrix).all():
            raise ValueError("expected one finite feature row per candidate")
        scores = (matrix / self.scale) @ self.coefficients
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite selector scores")
        return scores


def scored_poses(path, molecule):
    block = gemmi.cif.read_file(str(path)).sole_block()
    score_rows = [(int(model), float(score)) for model, score in
                  rows(block, "_fixed_dock_pose.", ("model_id", "score"))]
    scores = dict(score_rows)
    atom_models = {int(model) for model in block.find_values("_atom_site.pdbx_PDB_model_num")}
    if not scores or len(score_rows) != len(scores) or scores.keys() != atom_models or min(scores) < 1:
        raise ValueError("pose mmCIF needs one native score per positive model ID")
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("pose mmCIF contains a nonfinite native score")
    models = sorted(scores)[:MAX_MODES]
    poses = fixed_poses(path, molecule)[:MAX_MODES]
    xyz = np.array([pose.GetConformer().GetPositions() for pose in poses])
    if not np.isfinite(xyz).all():
        raise ValueError("pose mmCIF contains a nonfinite heavy-atom coordinate")
    return models, np.array([scores[model] for model in models]), xyz


def receptor_points(path, chain):
    block = gemmi.cif.read_file(str(path)).sole_block()
    points, polar_points = [], []
    fields = ("type_symbol", "Cartn_x", "Cartn_y", "Cartn_z", "group_PDB", "occupancy", "label_asym_id")
    for symbol, x, y, z, record, occupancy, label in rows(block, "_atom_site.", fields):
        element = symbol.upper()
        if record != "ATOM" or (chain and label != chain) or element in {"H", "D"} or float(occupancy or 1) <= 0:
            continue
        point = (float(x), float(y), float(z))
        points.append(point)
        if element in {"N", "O", "S"}:
            polar_points.append(point)
    if not points:
        raise ValueError("receptor mmCIF has no occupied ATOM heavy-atom sites")
    return points, polar_points


def geometry_features(xyz, receptor, polar_receptor, polar_atoms):
    nearest, _ = cKDTree(receptor).query(xyz)
    contacts = [(nearest < cutoff).mean(axis=1) for cutoff in (2.2, 4.0, 5.5)]
    polar_contacts = np.zeros(len(xyz))
    if polar_atoms and polar_receptor:
        nearest_polar, _ = cKDTree(polar_receptor).query(xyz[:, polar_atoms])
        polar_contacts = (nearest_polar < 3.5).sum(axis=1) / xyz.shape[1]
    pair_rmsd = np.sqrt(np.mean(np.sum((xyz[:, None] - xyz[None, :]) ** 2, axis=3), axis=2))
    peer_rmsd = np.minimum(pair_rmsd, 5).sum(axis=1) / max(len(xyz) - 1, 1)
    return np.column_stack([*contacts, np.minimum(nearest, 7).mean(axis=1), polar_contacts, peer_rmsd])


def native_terms(binary, receptor, ligand, xyz, chain):
    minimum, maximum = xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1))
    box = [*(0.5 * (minimum + maximum)), *(maximum - minimum + 4)]
    payload = f"{len(xyz)}\n" + "\n".join(" ".join(map(str, p)) for p in xyz.reshape(-1, 3))
    command = [str(binary), str(receptor), chain, str(ligand), *map(str, box)]
    result = subprocess.run(command, input=payload, text=True, capture_output=True, timeout=35)
    if result.returncode:
        raise ValueError(result.stderr.strip() or result.stdout.strip() or f"native exporter exited {result.returncode}")
    lines = [line.split("\t") for line in result.stdout.splitlines()]
    if (not lines or lines[0][:2] != ["legacy", "in_box"] or len(lines[0]) <= 2
            or len(lines) != len(xyz) + 1 or any(len(line) != len(lines[0]) for line in lines[1:])):
        raise ValueError("native exporter returned an invalid term table")
    return lines[0][2:], np.array([line[2:] for line in lines[1:]], dtype=float)


def rank_poses(selector, receptor, ligand, poses, binary, *, chain=""):
    """Return the scored candidate list in descending selector order."""
    molecule, _ = read_ccd(ligand)
    remove_h = Chem.RemoveHsParameters()
    remove_h.removeIsotopes = True
    remove_h.removeDefiningBondStereo = True
    molecule = Chem.RemoveHs(molecule, remove_h)
    if not molecule.GetNumAtoms():
        raise ValueError("ligand CCD has no heavy atoms")

    model_ids, native_scores, xyz = scored_poses(poses, molecule)
    receptor_xyz, polar_xyz = receptor_points(receptor, chain)
    polar_atoms = [a.GetIdx() for a in molecule.GetAtoms() if a.GetAtomicNum() in {7, 8, 16}]
    geometry = geometry_features(xyz, receptor_xyz, polar_xyz, polar_atoms)
    names, terms = native_terms(binary, receptor, ligand, xyz, chain)
    heavy_count = molecule.GetNumAtoms()
    matrix = np.column_stack([(native_scores - native_scores[0]) / heavy_count, geometry, terms / heavy_count])
    scores = selector.scores(("native_gap_AU_per_atom", *GEOMETRY_FEATURES, *names), matrix)
    return sorted([
        {"model_id": model, "native_rank": rank, "native_score": float(native), "selector_score": float(score)}
        for rank, (model, native, score) in enumerate(zip(model_ids, native_scores, scores, strict=True), start=1)
    ], key=lambda pose: -pose["selector_score"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--receptor", required=True, type=Path, help="prepared receptor mmCIF used for docking")
    parser.add_argument("--ligand", required=True, type=Path, help="ligand CCD CIF used for docking")
    parser.add_argument("--poses", required=True, type=Path, help="scored Fixed Dock pose mmCIF")
    parser.add_argument("--chain", default="", help="same receptor label_asym_id restriction used for docking")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="frozen selector JSON")
    parser.add_argument("--pose-terms", type=Path, default=DEFAULT_TERMS, help="fixed-dock-pose-terms executable")
    args = parser.parse_args()
    try:
        selector = Selector.load(args.model)
        binary = args.pose_terms.resolve()
        with binary.open("rb") as stream:
            binary_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        ranked = rank_poses(selector, args.receptor, args.ligand, args.poses, binary, chain=args.chain)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    result = {
        "selected_model_id": ranked[0]["model_id"], "selected_native_rank": ranked[0]["native_rank"],
        "terms_binary_matches_training": (binary_sha256 == selector.terms_binary_sha256
                                          if selector.terms_binary_sha256 else None),
        "ranked_poses": ranked,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
