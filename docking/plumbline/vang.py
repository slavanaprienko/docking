"""Vang measures how pocket contacts resist internal rotations of a ligand.

Pinning one end of a rotatable bond would make a measurement depend on the
chosen root atom. Remove the best rigid-body motion from every derivative
first. Then the two choices of moving fragment describe the same internal
motion, up to sign. Normalize each column to a unit Cartesian displacement.
"""

import numpy as np

from docking.refine import shearwater

MEASURES = (
    "curvature",
    "log_volume",
    "softest",
    "stiffest",
    "engaged",
    "imbalance",
    "compliance",
)


def frame(xyz, graph):
    """Return the internal part of the Cartesian Jacobian in the ligand frame."""
    raw = shearwater.frame(xyz, shearwater.joints(graph))
    rigid, torsion = raw[:, :, :6], raw[:, :, 6:]
    if not torsion.shape[-1]:
        return torsion
    # Use a pseudoinverse so a collinear scaffold has no artificial rotation.
    flexible = torsion - rigid @ (np.linalg.pinv(rigid) @ torsion)
    norm = np.linalg.norm(flexible, axis=1, keepdims=True)
    return np.divide(flexible, norm, out=np.zeros_like(flexible), where=norm > 1e-8)


def response(internal, atoms, normals, weights):
    """Stiffness and response of the ligand's internal degrees of freedom.

    For pair j with unit contact vector u, D_j = u.T @ J_atom is its
    sensitivity to each internal motion. The positive semidefinite contact
    matrix is D.T W D. Accumulate the 3x3 blocks per atom first, to keep
    memory linear in contacts even for ligands with many rotatable bonds.
    """
    p, coordinates, k = internal.shape
    if not k or not len(weights):
        return np.zeros((p, len(MEASURES)), dtype=np.float32)
    n = coordinates // 3
    if coordinates % 3 or normals.shape != (len(weights), 3):
        raise ValueError("Invalid contact dimensions")
    if np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("Invalid contact strength")
    blocks = np.empty((p * n, 3, 3))
    force = np.empty((p * n, 3))
    for i in range(3):
        component = normals[:, i] * weights
        force[:, i] = np.bincount(atoms, weights=component, minlength=p * n)
        for j in range(i + 1):
            blocks[:, i, j] = blocks[:, j, i] = np.bincount(
                atoms, weights=component * normals[:, j], minlength=p * n
            )
    local = blocks @ internal.reshape(p * n, 3, k)
    transpose = internal.transpose(0, 2, 1)
    gram = transpose @ local.reshape(p, coordinates, k)
    gradient = transpose @ force.reshape(p, coordinates, 1)
    eigen = np.maximum(0.0, np.linalg.eigvalsh(gram))
    # Unit intrinsic stiffness regularizes motions exposed to solvent.
    change = np.linalg.solve(gram + np.eye(k), gradient)
    diagonal = np.diagonal(gram, axis1=1, axis2=2)
    result = np.column_stack(
        [
            eigen.mean(1),
            np.log1p(eigen).mean(1),
            eigen[:, 0],
            eigen[:, -1],
            (diagonal / (1.0 + diagonal)).mean(1),
            np.square(gradient).mean((1, 2)),
            (gradient * change).mean((1, 2)),
        ]
    ).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite internal contact response")
    return result
