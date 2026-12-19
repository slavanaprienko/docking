"""Transfer typed local anchor evidence through partial atom assignments."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


_FLOOR = .12
_SPACE_SIGMA = 1.20
_PAIR_SIGMA = .80
_CONSENSUS_SIGMA = .85
_NEIGHBOR_RADIUS = 6.
_SHELLS = ((2.10, .85), (3.45, 1.), (4.80, 1.15))
_ROLE_COUNT = 10
_HALOGENS = (9, 17, 35, 53)
_METALS = (3, 4, 11, 12, 13, 19, 20, 24, 25, 26, 27, 28, 29, 30, 37, 38, 48, 56, 78, 79, 80)
_BONDS = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE,
          "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}
_DONOR = Chem.MolFromSmarts("[#7,#8,#16;!H0]")
_ACCEPTOR = Chem.MolFromSmarts(
    "[$([nH0;D2;+0]),$([N;v3;+0;!$([N]-[C,S,P](=[O,S,N]))]),"
    "$([o,s;+0]),$([O;v2;H0;+0]),$([O;v2;H1;+0;!$([O]~[C,S,P](=[O,S,N]))]),"
    "$([S;v2;H0;+0]),$([#7,#8,#16;-1])]"
)
_STATS = ("score", "coverage", "coherence", "certainty")


def _names(values):
    if isinstance(values, (str, bytes)):
        raise TypeError("names must be a sequence of CCD atom names")
    names = tuple(name.decode("utf-8") if isinstance(name, bytes) else name for name in values)
    if not names or any(not isinstance(name, str) or not name or "\x00" in name for name in names):
        raise ValueError("names must contain nonempty CCD atom names")
    if len(set(names)) != len(names):
        raise ValueError("repeated atom names")
    return names


@dataclass(frozen=True)
class _Ligand:
    elements: np.ndarray
    aromatic: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    charge: np.ndarray
    roles: np.ndarray
    symmetry: np.ndarray
    first_shell: np.ndarray
    second_shell: np.ndarray


def _read_ccd(path, names):
    block = gemmi.cif.read_file(str(path)).sole_block()
    rows = block.find("_chem_comp_atom.", ("atom_id", "type_symbol", "?charge"))
    builder = Chem.RWMol()
    indices = {}
    heavy = set()
    for row in rows:
        name, element = row.str(0), row.str(1).upper()
        if not name or not element or name in indices:
            raise ValueError(f"Invalid or repeated CCD atom {name!r} in {path}")
        atom = Chem.Atom("H" if element in ("D", "T") else element.capitalize())
        if element in ("D", "T"):
            atom.SetIsotope(2 if element == "D" else 3)
        if row.has(2) and row.str(2):
            atom.SetFormalCharge(int(row.str(2)))
        indices[name] = builder.AddAtom(atom)
        if atom.GetAtomicNum() != 1:
            heavy.add(name)
    if heavy != set(names):
        raise ValueError(f"Pose atom names disagree with the CCD heavy atoms in {path}")

    bonds = block.find("_chem_comp_bond.", ("atom_id_1", "atom_id_2", "value_order"))
    seen = set()
    for row in bonds:
        left, right, order = row.str(0), row.str(1), row.str(2).upper()
        label = frozenset((left, right))
        if len(label) != 2 or label in seen or left not in indices or right not in indices or order not in _BONDS:
            raise ValueError(f"Invalid or unsupported CCD bond {left!r}, {right!r}, {order!r} in {path}")
        seen.add(label)
        i, j = indices[left], indices[right]
        builder.AddBond(i, j, _BONDS[order])
        if order == "AROM":
            builder.GetAtomWithIdx(i).SetIsAromatic(True)
            builder.GetAtomWithIdx(j).SetIsAromatic(True)
    mol = builder.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Cannot sanitize CCD graph in {path}") from error

    order = [indices[name] for name in names]
    atoms = [mol.GetAtomWithIdx(i) for i in order]
    elements = np.array([atom.GetAtomicNum() for atom in atoms])
    charge = np.array([atom.GetFormalCharge() for atom in atoms])
    aromatic = np.array([atom.GetIsAromatic() for atom in atoms])
    flags = []
    for pattern in (_DONOR, _ACCEPTOR):
        included = {i for (i,) in mol.GetSubstructMatches(pattern, maxMatches=mol.GetNumAtoms())}
        flags.append(np.array([i in included for i in order]))
    donor, acceptor = flags
    donor &= charge >= 0
    roles = np.select((np.isin(elements, _METALS), charge > 0, charge < 0, np.isin(elements, _HALOGENS),
                       donor & acceptor, donor, acceptor, aromatic, elements == 6),
                      (7, 5, 6, 8, 4, 2, 3, 1, 0), default=9)
    symmetry = np.asarray(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=False))[order]
    position = {index: i for i, index in enumerate(order)}
    first_shell = np.zeros((len(order), 4 * _ROLE_COUNT), dtype=np.float64)
    for bond in mol.GetBonds():
        a = position.get(bond.GetBeginAtomIdx())
        b = position.get(bond.GetEndAtomIdx())
        if a is not None and b is not None:
            slot = 3 if bond.GetIsAromatic() else int(bond.GetBondTypeAsDouble()) - 1
            first_shell[a, slot * _ROLE_COUNT + roles[b]] += 1
            first_shell[b, slot * _ROLE_COUNT + roles[a]] += 1
    topological = Chem.GetDistanceMatrix(mol)[np.ix_(order, order)]
    second_shell = (topological == 2) @ np.eye(_ROLE_COUNT)[roles]
    return _Ligand(elements, aromatic, donor, acceptor, charge, roles, symmetry, first_shell, second_shell)


def _overlap(a, b):
    a, b = a[:, None, :], b[None, :, :]
    return (1. + np.minimum(a, b).sum(axis=-1)) / (1. + np.maximum(a, b).sum(axis=-1))


def _chemical_affinity(q, a):
    same_element = q.elements[:, None] == a.elements[None, :]
    q_polar = q.donor | q.acceptor
    a_polar = a.donor | a.acceptor
    same_polar = (q.donor[:, None] == a.donor) & (q.acceptor[:, None] == a.acceptor)
    shared = (q.donor[:, None] & a.donor) | (q.acceptor[:, None] & a.acceptor)
    both_apolar = ~q_polar[:, None] & ~a_polar
    both_carbon = (q.elements[:, None] == 6) & (a.elements == 6)
    chemical = np.where(both_apolar & same_element, np.where(both_carbon, 1., .55), 0.)
    chemical = np.where(shared, np.where(same_element, 1., .70) * np.where(same_polar, 1., .83), chemical)

    q_charge, a_charge = np.sign(q.charge)[:, None], np.sign(a.charge)[None, :]
    both_charged = (q_charge != 0) & (a_charge != 0)
    same_charge = both_charged & (q_charge == a_charge)
    chemical = np.where(same_charge, np.maximum(chemical, np.where(same_element, .92, .67)), chemical)
    q_halogen, a_halogen = np.isin(q.elements, _HALOGENS)[:, None], np.isin(a.elements, _HALOGENS)
    chemical = np.where(q_halogen | a_halogen,
                        np.where(q_halogen & a_halogen, np.where(same_element, 1., .60), 0.), chemical)
    q_metal, a_metal = np.isin(q.elements, _METALS)[:, None], np.isin(a.elements, _METALS)
    chemical = np.where(q_metal | a_metal, np.where(q_metal & a_metal & same_element, .95, 0.), chemical)
    chemical *= np.where((q_charge != 0) ^ (a_charge != 0), .35, 1.)
    chemical = np.where(both_charged & ~same_charge, 0., chemical)

    local = .60 + .25 * _overlap(q.first_shell, a.first_shell) + .15 * _overlap(q.second_shell, a.second_shell)
    return chemical * local * np.where(q.aromatic[:, None] == a.aromatic, 1., .72)


def _xyz(values, dims, atom_count, label):
    xyz = np.asarray(values)
    if xyz.ndim != dims or xyz.shape[-2:] != (atom_count, 3) or np.iscomplexobj(xyz):
        raise ValueError(f"{label} coordinates must have trailing shape ({atom_count}, 3)")
    xyz = np.asarray(xyz, dtype=np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError(f"{label} coordinates must be finite")
    return xyz


def _distances(xyz):
    with np.errstate(over="ignore"):
        delta = xyz[:, :, None, :] - xyz[:, None, :, :]
        return np.sqrt(np.einsum("...i,...i->...", delta, delta))


def _taper(distance):
    with np.errstate(over="ignore"):
        taper = np.maximum(0., 1. - (distance / _NEIGHBOR_RADIUS) ** 2) ** 2
    index = np.arange(distance.shape[1])
    taper[:, index, index] = 0.
    return taper


def _local_geometry(distance, taper, roles):
    unit_roles = np.eye(_ROLE_COUNT)[roles]
    with np.errstate(over="ignore"):
        histograms = [(taper * np.exp(-((distance - center) / width) ** 2)) @ unit_roles
                      for center, width in _SHELLS]
    features = np.sqrt(np.concatenate(histograms, axis=-1))
    norm = np.linalg.norm(features, axis=-1, keepdims=True)
    return np.divide(features, norm, out=features, where=norm > 0.)


@dataclass(frozen=True)
class _Anchor:
    xyz: np.ndarray
    distances: np.ndarray
    geometry: np.ndarray
    geometry_squared: np.ndarray
    affinity: np.ndarray
    symmetry: np.ndarray
    weight: float


def _assign(utility):
    k, m, _ = utility.shape
    # A positive partial assignment can always be completed to a rectangular
    # assignment with unused zero edges. Only positive surplus edges are kept.
    surplus = np.maximum(utility - _FLOOR, 0.)
    matched = np.full((k, m), -1, dtype=np.intp)
    for pose in np.flatnonzero(surplus.any(axis=(1, 2))):
        rows, columns = linear_sum_assignment(surplus[pose], maximize=True)
        supported = surplus[pose, rows, columns] > 0.
        matched[pose, rows[supported]] = columns[supported]
    return matched


def _coherence(query_dist, taper, anchor_dist, matches, strength):
    residual = anchor_dist[matches[:, :, None], matches[:, None, :]]
    residual -= query_dist
    with np.errstate(over="ignore"):
        residual /= _PAIR_SIGMA
        np.square(residual, out=residual)
        residual *= -.5
        np.exp(residual, out=residual)
    weights = taper * strength[:, None, :]
    support = np.einsum("...i,...i->...", weights, residual)
    total = weights.sum(axis=-1)
    return (.45 + support) / (.45 + total), total / (.55 + total)


def _certainty(utility, matches, valid, strength, query_symmetry, anchor_symmetry):
    k, m = matches.shape
    poses, atoms = np.nonzero(valid)
    alternatives = utility.copy()
    alternatives[poses, atoms, matches[poses, atoms]] = 0.
    row_other = alternatives.max(axis=2)
    col_other = np.take_along_axis(alternatives.max(axis=1), matches, axis=1)
    competing = np.maximum(np.maximum(row_other, col_other), _FLOOR)
    margin = np.maximum(strength - competing, 0.)
    confidence = .20 + .80 * np.minimum(1., margin / .25)

    symmetric = np.zeros((k, m))
    if len(np.unique(anchor_symmetry)) < len(anchor_symmetry):
        same = anchor_symmetry[matches, None] == anchor_symmetry[None, None, :]
        symmetric = np.where(same, alternatives, 0.).max(axis=2)
    if len(np.unique(query_symmetry)) < m:
        same = query_symmetry[:, None] == query_symmetry[None, :]
        by_column = np.take_along_axis(alternatives.transpose(0, 2, 1), matches[:, :, None], axis=1)
        symmetric = np.maximum(symmetric, np.where(same[None], by_column, 0.).max(axis=2))
    symmetry_weight = np.where(symmetric > _FLOOR, np.clip((strength - symmetric) / .18, 0., 1.), 1.)
    return confidence * symmetry_weight


def _evaluate_anchor(xyz, distances, taper, geometry, geometry_squared, query_symmetry, anchor, displacement):
    k, m, _ = xyz.shape
    n = len(anchor.xyz)
    squared = cdist(xyz.reshape(-1, 3), anchor.xyz, "sqeuclidean").reshape(k, m, n)
    context = geometry @ anchor.geometry.T
    context += 1. - .5 * geometry_squared[:, None]
    context -= .5 * anchor.geometry_squared
    np.clip(context, 0., 1., out=context)
    utility = (np.exp(-squared / (2 * _SPACE_SIGMA**2)) * anchor.affinity
               * (.60 + .40 * context.reshape(k, m, n)))
    assigned = _assign(utility)
    valid = assigned >= 0
    matches = assigned.clip(min=0)
    strength = np.take_along_axis(utility, matches[:, :, None], axis=2)[:, :, 0] * valid
    coherence, support = _coherence(distances, taper, anchor.distances, matches, strength)
    certainty = _certainty(utility, matches, valid, strength, query_symmetry, anchor.symmetry)
    if displacement:
        delta = np.subtract(anchor.xyz[matches], xyz, out=np.zeros_like(xyz), where=valid[:, :, None])
        weight = strength * coherence * certainty * (.55 + .45 * support)
        return None, delta, weight
    rank = strength * (.45 + .55 * coherence) * (.50 + .50 * certainty)
    total = strength.sum(axis=1)
    consensus = (
        rank.mean(axis=1), valid.mean(axis=1),
        np.divide((strength * coherence).sum(axis=1), total, out=np.zeros(k), where=total > 0.),
        np.divide((strength * certainty).sum(axis=1), total, out=np.zeros(k), where=total > 0.),
    )
    return consensus, None, None


@dataclass(frozen=True)
class AnchorField:
    names: tuple[str, ...]
    _order: np.ndarray
    _roles: np.ndarray
    _symmetry: np.ndarray
    _anchors: tuple[_Anchor, ...]

    def _evaluate(self, xyz, displacement):
        xyz = _xyz(xyz, 3, len(self.names), "Query pose")[:, self._order]
        k, m, _ = xyz.shape
        result = {name: np.zeros(k) for name in _STATS}
        if displacement:
            vector_sum = np.zeros((k, m, 3))
            weight_sum = np.zeros((k, m))
            second = np.zeros((k, m))
        if k and self._anchors:
            distances = _distances(xyz)
            taper = _taper(distances)
            geometry = _local_geometry(distances, taper, self._roles).reshape(k * m, -1)
            geometry_squared = np.einsum("ij,ij->i", geometry, geometry)
            distances[taper == 0.] = 0.
            for anchor in self._anchors:
                diagnostics, delta, weights = _evaluate_anchor(
                    xyz, distances, taper, geometry, geometry_squared, self._symmetry, anchor, displacement)
                if displacement:
                    weighted = anchor.weight * weights
                    weight_sum += weighted
                    vector_sum += weighted[:, :, None] * delta
                    second += weighted * np.einsum("kmi,kmi->km", delta, delta)
                else:
                    for name, score in zip(_STATS, diagnostics, strict=True):
                        result[name] += anchor.weight * score
        if not displacement:
            return result

        mean = np.divide(vector_sum, weight_sum[:, :, None], out=vector_sum,
                         where=weight_sum[:, :, None] > 0.)
        mean_squared = np.divide(second, weight_sum, out=second, where=weight_sum > 0.)
        disagreement = np.maximum(0., mean_squared - np.einsum("kmi,kmi->km", mean, mean))
        confidence = weight_sum * np.exp(-disagreement / (2 * _CONSENSUS_SIGMA**2))
        original = np.argsort(self._order)
        return np.ascontiguousarray(mean[:, original]), np.ascontiguousarray(confidence[:, original])

    def score(self, xyz):
        """Return higher-is-better score, matched coverage, coherence and certainty."""
        return self._evaluate(xyz, displacement=False)

    def displacement(self, xyz):
        """Return suggested Å shifts and confidence in the supplied query atom order."""
        return self._evaluate(xyz, displacement=True)


def setup(query_ccd: str | Path, names, anchors) -> AnchorField:
    """Build a CCD-typed field from weighted, already aligned earlier ligands."""
    names = _names(names)
    canonical = tuple(sorted(names))
    supplied = {name: i for i, name in enumerate(names)}
    order = np.array([supplied[name] for name in canonical], dtype=np.intp)
    anchors = tuple(anchors)
    if not anchors:
        return AnchorField(names, order, np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), ())
    query = _read_ccd(query_ccd, canonical)
    compiled = []
    for source in anchors:
        source_names = _names(source["names"])
        canonical_source = tuple(sorted(source_names))
        source_order = {name: i for i, name in enumerate(source_names)}
        source_xyz = _xyz(source["xyz"], 2, len(source_names), "Anchor")
        source_xyz = source_xyz[[source_order[name] for name in canonical_source]]
        weight = float(source["weight"])
        if not np.isfinite(weight) or weight <= 0.:
            raise ValueError("Anchor weights must be finite and positive")
        ligand = _read_ccd(source["ccd"], canonical_source)
        affinity = _chemical_affinity(query, ligand)
        if np.any(affinity > _FLOOR):
            distances = _distances(source_xyz[None, :, :])
            geometry = _local_geometry(distances, _taper(distances), ligand.roles)[0]
            squared = np.einsum("ij,ij->i", geometry, geometry)
            compiled.append(_Anchor(source_xyz, distances[0], geometry, squared, affinity, ligand.symmetry, weight))
    if compiled:
        maximum = max(anchor.weight for anchor in compiled)
        denominator = sum(anchor.weight / maximum for anchor in compiled)
        compiled = [replace(a, weight=(a.weight / maximum) / denominator) for a in compiled]
    return AnchorField(names, order, query.roles, query.symmetry, tuple(compiled))
