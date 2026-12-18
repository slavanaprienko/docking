"""Rigid training features and reference-derived displacements."""

from collections import Counter

import numpy as np

from .sampling import automorphisms, nearest_reference, rigid_selection


def targets(xyz, reference, distances, twist_module):
    basis = twist_module.basis(xyz)
    twist = twist_module.project(xyz, reference - xyz)
    q = basis["q"]
    displacement = twist[:, None, :3] + np.cross(twist[:, None, 3:], q)
    magnitude = np.sqrt(np.square(displacement).sum(-1).mean(-1))
    amount = np.minimum(1., 1.20 / np.maximum(1.e-6, magnitude)) * np.clip(4. - distances, 0., 1.)
    return {"q": q.astype(np.float32), "inverse": basis["inverse"].astype(np.float32),
            "target": (displacement * amount[:, None, None]).astype(np.float32),
            "weight": np.where(distances > 4., .20, 1.).astype(np.float32)}


def sample(case, molecule, labels, modules, library_path=None):
    if (labels.shape != (len(case.poses),) or not np.isfinite(labels).all()
            or np.any(labels < 0)):
        raise ValueError("Invalid rigid training labels")
    indices = rigid_selection(case.energies, case.modes, case.poses, labels)
    selected = case.poses[indices].astype(np.float64)
    correspondences, capped = automorphisms(molecule)
    ref, distances, symmetry = nearest_reference(selected, case.reference, correspondences)
    native = modules.native.library(library_path)
    receptor, pose_rows, ordered, inverse = modules.inputs.ordered_rows(
        native, case.receptor, case.ligand, case.names, selected)
    if not np.array_equal(inverse, np.arange(len(case.names))) or not np.array_equal(ordered, selected):
        raise ValueError("Rigid feature atom order differs from the native pool")
    s, v = modules.native.features(native, receptor, pose_rows)
    values = {"ids": indices, "sym": symmetry, "d": distances, "s": s.astype(np.float16),
              "v": v.astype(np.float16), **targets(selected, ref, distances, modules.twist)}
    info = {"key": case.key, "n_atoms": selected.shape[1], "matches": len(correspondences),
            "capped": bool(capped), "discrepancy_A": float(abs(distances - labels[indices]).max()),
            "close": int((distances < 2).sum()), "live": int((distances < 4).sum())}
    return values, info


def weights(data):
    groups = Counter(row["component"] for row in data)
    scales = {row["key"]: 1. / np.sqrt(groups[row["component"]]) for row in data}
    mean = np.mean(list(scales.values()))
    return {key: value / mean for key, value in scales.items()}
