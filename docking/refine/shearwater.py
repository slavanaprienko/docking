"""Shearwater. Resolve a local displacement field into chemically allowed motions.

A ligand can move as a whole and rotate about acyclic single bonds. The
linearization is used to choose angles only. We always apply finite rotations
to preserve covalent distances, ring geometry and the handedness of each atom.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski
from scipy.spatial.transform import Rotation
from scipy.special import softmax

from .rigid._inputs import ordered_rows
from .rigid._map import _numeric, _forward
from .rigid._native import features
from .rigid._models import load
from .rigid._twist import basis


@dataclass(frozen=True)
class Joints:
    a: np.ndarray
    b: np.ndarray
    moving: np.ndarray
    pairs: tuple
    contact: np.ndarray


def joints(graph):
    """Cut only rotatable bridges. Keep amides, esters and rings intact."""
    n = graph.GetNumAtoms()
    if not n or graph.GetNumHeavyAtoms() != n:
        raise ValueError("Shearwater requires the heavy-atom query graph")
    groups = []
    neighborhood = [{b.GetIdx() for b in a.GetNeighbors()} for a in graph.GetAtoms()]
    for x, y in graph.GetSubstructMatches(Lipinski.RotatableBondSmarts):
        bond = graph.GetBondBetweenAtoms(x, y)
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        if bond.GetIsConjugated() and any(graph.GetAtomWithIdx(i).GetAtomicNum() != 6 for i in (x, y)):
            continue
        active = {y}
        pending = [y]
        while pending:
            for target in neighborhood[pending.pop()] - active - {x}:
                active.add(target)
                pending.append(target)
        if 2 * len(active) > n:
            x, y = y, x
            active = set(range(n)) - active
        if 1 < len(active) < n - 1:
            groups.append((x, y, active))
    groups.sort(key=lambda g: -len(g[2]))
    a = np.array([u for u, _, _ in groups], dtype=np.intp)
    b = np.array([v for _, v, _ in groups], dtype=np.intp)
    moving = np.zeros((len(groups), n), bool)
    for i, (_, _, group) in enumerate(groups):
        moving[i, sorted(group)] = True
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRvdw(a.GetAtomicNum()) for a in graph.GetAtoms()])
    u, v = np.where(np.triu(Chem.GetDistanceMatrix(graph) >= 4, 1))
    between = np.any(moving[:, u] != moving[:, v], axis=0)
    pairs = u[between], v[between]
    contact = 0.77 * (radii[pairs[0]] + radii[pairs[1]])
    return Joints(a, b, moving, pairs, contact)


def frame(xyz, structure):
    """Jacobian for translation, rotation in radians and each internal rotation."""
    x = np.asarray(xyz, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (structure.moving.shape[1], 3) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite poses in query atom order")
    centered = x - x.mean(1, keepdims=True)
    out = np.empty((*x.shape, 6 + len(structure.a)))
    out[..., :3] = np.eye(3)
    out[..., 3:6] = np.cross(np.eye(3), centered[:, :, None]).swapaxes(2, 3)
    if len(structure.a):
        axis = x[:, structure.b] - x[:, structure.a]
        length = np.linalg.norm(axis, axis=-1, keepdims=True)
        if length.min() < 0.25:
            raise ValueError("Degenerate rotatable bond")
        derivative = np.cross((axis / length)[:, :, None], x[:, None] - x[:, structure.a, None])
        derivative *= structure.moving[None, :, :, None]
        out[..., 6:] = derivative.transpose(0, 2, 3, 1)
    return out.reshape(len(x), -1, out.shape[-1])


def solve(jacobian, field, *, stiffness=5.0, max_turn=0.38):
    """Damped inverse kinematics with a penalty for changes in dihedrals."""
    if (
        not np.isfinite(field).all()
        or not np.isfinite([stiffness, max_turn]).all()
        or stiffness < 0.0
        or max_turn < 0.0
    ):
        raise ValueError("Invalid adjustment")
    n, _, variables = jacobian.shape
    jt = jacobian.transpose(0, 2, 1)
    gram = jt @ jacobian
    ridge = np.full(variables, max(stiffness, 0.001))
    ridge[:3] = 0.04
    ridge[3:6] = 0.40
    step = np.linalg.solve(gram + np.diag(ridge), jt @ field.reshape(n, -1, 1))[..., 0]
    step[:, 6:] = np.clip(step[:, 6:], -max_turn, max_turn)
    norm = np.linalg.norm(step[:, 3:6], axis=-1, keepdims=True)
    step[:, 3:6] *= np.minimum(1.0, 0.35 / np.maximum(1.0e-8, norm))
    return step


def apply(xyz, structure, step):
    """Use the current bond axis after every upstream rotation."""
    moved = np.array(xyz, dtype=float, copy=True)
    for i, (a, b) in enumerate(zip(structure.a, structure.b, strict=True)):
        group = structure.moving[i]
        u = moved[:, b] - moved[:, a]
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        rotation = Rotation.from_rotvec(u * step[:, i + 6, None]).as_matrix()
        shift = moved[:, a, None]
        moved[:, group] = (moved[:, group] - shift) @ rotation.transpose(0, 2, 1) + shift
    center = xyz.mean(1, keepdims=True)
    rotation = Rotation.from_rotvec(step[:, 3:6]).as_matrix()
    return (moved - center) @ rotation.transpose(0, 2, 1) + center + step[:, None, :3]


def contact_floor(x, structure):
    u, v = structure.pairs
    distances = np.linalg.norm(x[:, u] - x[:, v], axis=-1)
    return np.minimum(distances, structure.contact)


def safe_move(native, rec, rows, x, structure, scores, step, *, max_rms=0.95):
    moved = x.copy()
    accepted = np.zeros(len(x))
    protein_floor = np.minimum(scores, -0.74) - 0.02
    within = contact_floor(x, structure) - 0.05
    pending = np.arange(len(x))
    for amount in (1.0, 0.5, 0.25):
        if not len(pending):
            break
        next_pose = apply(x[pending], structure, amount * step[pending])
        check = rows[pending].copy()
        check[..., :3] += next_pose - x[pending]
        # The steric guard uses distances alone. No old bond direction
        # enters the new contact distances.
        updated, _ = features(native, rec, check)
        valid = (updated[..., -1] >= protein_floor[pending]).all(1)
        valid &= np.square(next_pose - x[pending]).sum(2).mean(1) <= max_rms**2
        valid &= (contact_floor(next_pose, structure) >= within[pending]).all(1)
        moved[pending[valid]] = next_pose[valid]
        accepted[pending[valid]] = amount
        pending = pending[~valid]
    return moved, accepted


def directions(native, receptor, ligand, names, x, models, chain=None):
    rec, rows, xyz, inverse = ordered_rows(native, receptor, ligand, names, x, chain=chain)
    if not np.array_equal(inverse, np.arange(len(names))):
        raise ValueError("Query atoms must be in CCD order")
    scalar, vector = features(native, rec, rows)
    q = basis(xyz)["q"].astype(np.float32)
    inputs, vectors = _numeric(scalar, vector, q)
    field = np.mean([_forward(inputs, vectors, m) for m in models], axis=0)
    return rec, rows, scalar[..., -1], field, inputs, vectors


def drift(xyz, quality):
    """Local mean shift of each atom over competing poses of this same query.

    Keep the winner's own mass in the denominator. An atom unsupported by
    nearby candidates should barely move, even when another basin is strong.
    """
    x = np.asarray(xyz, float)
    quality = np.asarray(quality, float)
    if (
        x.ndim != 3
        or not 1 <= len(x) <= 24
        or x.shape[-1] != 3
        or not x.shape[1]
        or quality.shape != (len(x),)
        or not np.isfinite(x).all()
        or not np.isfinite(quality).all()
    ):
        raise ValueError("Expected a finite vote and matching coordinates for each pose")
    vectors = x[None] - x[:, None]
    d2 = np.square(vectors).sum(-1)
    weights = softmax(quality * 1.8)
    kernel = np.exp(-0.5 * d2 / 1.8**2) * weights[None, :, None]
    return np.einsum("ijak,ija->iak", vectors, kernel) / (0.12 + kernel.sum(1)[..., None])


@dataclass(frozen=True)
class Local:
    receptor: np.ndarray
    rows: np.ndarray
    gaps: np.ndarray
    joints: Joints
    jacobian: np.ndarray
    force: np.ndarray
    learned: np.ndarray | None = None


def prepare(native, receptor, ligand, graph, x, model_dir, chain, center, weights=()):
    names = tuple(a.GetProp("ccd_name") for a in graph.GetAtoms())
    rec, rows, gaps, field, local, vectors = directions(
        native, receptor, ligand, names, x, load(Path(model_dir) / "rigid"), chain
    )
    structure = joints(graph)
    learned = None
    if weights:
        from . import helm
        from .context import atom_features

        environment, _ = atom_features(receptor, ligand, names, x, native=native, chain=chain)
        scalar, tensor = helm.features(x, field, local, vectors, environment.astype(np.float16), center)
        learned = np.mean(
            [helm.predict(helm.load(path, checksum), scalar, tensor, field) for path, checksum in weights],
            axis=0,
        )
    return Local(rec, rows, gaps, structure, frame(x, structure), field, learned)


def correct(
    native,
    context,
    ranked,
    quality,
    *,
    strength=1.0,
    support=0.8,
    learned=0.0,
    stiffness=4.0,
    proposal=None,
    steering=0.0,
):
    """Correct the shortlisted coordinates while keeping every ranking decision fixed."""
    if not np.isfinite([strength, support, learned, steering]).all() or not 0.0 <= learned <= 1.0:
        raise ValueError("Invalid correction weights")
    x = ranked.input_xyz
    force = context.force
    if learned:
        if context.learned is None:
            raise ValueError("The learned motion requires a Helm checkpoint")
        force = (1.0 - learned) * force + learned * context.learned
    field = strength * force + support * drift(x, quality)
    if steering:
        if proposal is None or proposal.shape != x.shape or not np.isfinite(proposal).all():
            raise ValueError("Expected an atom-level recommendation per candidate")
        field = field + steering * proposal
    step = solve(context.jacobian, field, stiffness=stiffness)
    moved, factors = safe_move(native, context.receptor, context.rows, x, context.joints, context.gaps, step)
    displacement = np.sqrt(np.square(moved - x).sum(2).mean(1))
    details = dict(
        ranked.diagnostics,
        step_factor=factors.tolist(),
        displacement_A=displacement.tolist(),
        shearwater=dict(
            torsions=len(context.joints.a),
            strength=strength,
            support=support,
            learned=learned,
            stiffness=stiffness,
            steering=steering,
        ),
    )
    return replace(ranked, xyz=moved, diagnostics=details)
