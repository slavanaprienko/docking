"""Shared training definitions for reference symmetry and native pose sampling."""

from hashlib import sha256

import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski
from scipy.optimize import linear_sum_assignment

MAP_CAP = 4096


def resonance_graph(molecule):
    """Treat equivalent charged/oxo terminal N and O as the same graph site."""
    graph = Chem.RWMol(molecule)
    for atom in graph.GetAtoms():
        atom.SetIsotope(0)
        atom.SetAtomMapNum(0)
        for element in (7, 8):
            ends = [a for a in atom.GetNeighbors()
                    if a.GetDegree() == 1 and a.GetAtomicNum() == element]
            bonds = [graph.GetBondBetweenAtoms(atom.GetIdx(), end.GetIdx()) for end in ends]
            if len(ends) >= 2 and {bond.GetBondTypeAsDouble() for bond in bonds} == {1., 2.}:
                for end, bond in zip(ends, bonds, strict=True):
                    end.SetFormalCharge(0)
                    end.SetNumExplicitHs(0)
                    end.SetNoImplicit(True)
                    bond.SetBondType(Chem.BondType.SINGLE)
    graph.UpdatePropertyCache(strict=False)
    return graph


def orbits(molecule):
    return np.asarray(Chem.CanonicalRankAtoms(resonance_graph(molecule), breakTies=False,
                                              includeChirality=False, includeIsotopes=False))


def automorphisms(molecule):
    graph = resonance_graph(molecule)
    matches = graph.GetSubstructMatches(graph, useChirality=False, uniquify=False, maxMatches=MAP_CAP)
    if not matches:
        raise ValueError("No ligand self-mapping")
    return np.asarray(matches), len(matches) == MAP_CAP


def shuffled_sites(molecule, key, group):
    """Derange complete trajectories with the original seeded chemical costs."""
    seed = int.from_bytes(sha256(("site-labels/v1/" + key).encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    n = len(group)
    if n < 2:
        raise ValueError("Site permutation requires at least two heavy atoms")
    atom = molecule.GetAtoms()
    donors = {i for (i,) in Lipinski._HDonors(molecule)}
    acceptors = {i for (i,) in Lipinski._HAcceptors(molecule)}
    distance = 100. * (group[:, None] == group)
    columns = (([a.GetAtomicNum() for a in atom], 4.), ([a.GetDegree() for a in atom], 1.),
               ([a.GetIsAromatic() for a in atom], 2.), ([i in donors for i in range(n)], 1.),
               ([i in acceptors for i in range(n)], 1.))
    for values, weight in columns:
        values = np.asarray(values)
        distance += weight * (values[:, None] != values)
    distance += np.eye(n) * 200. + rng.random((n, n)) * .1
    _, permutation = linear_sum_assignment(distance)
    if np.any(permutation == np.arange(n)):
        raise ValueError("Site assignment did not derange all heavy atoms")
    return permutation


def site_controls(energy, modes):
    ordered = np.argsort(energy, kind="stable")
    count = len(ordered)
    spaced = ordered[np.linspace(0, min(count, max(20, count // 5)) - 1, min(24, count), dtype=int)]
    selected = np.zeros(count, dtype=bool)
    selected[np.r_[modes, ordered[:48], spaced].astype(int)] = True
    return ordered[selected[ordered]]


def diverse_positions(points, ids, count):
    selected = []
    for j in ids:
        if not selected or np.min(np.square(points[selected] - points[j]).sum(1)) >= .75**2:
            selected.append(int(j))
            if len(selected) == count:
                break
    return selected


def choice_examples(case, molecule):
    """Form one LambdaRank group for each site with positive and negative placements."""
    subset = site_controls(case.energies, case.modes)
    xyz = case.poses[subset].astype(np.float64)
    group = orbits(molecule)
    other = shuffled_sites(molecule, case.key, group)
    positions, sites, null, labels, lengths, positives = [], [], [], [], [], []
    for i, orbit in enumerate(group):
        points = xyz[:, i, :]
        error = np.sqrt(np.min(np.square(points[:, None, :] - case.reference[None, group == orbit, :])
                               .sum(2), 1))
        close = diverse_positions(points, np.flatnonzero(error <= 1.5), 4)
        far = diverse_positions(points, np.flatnonzero(error >= 2.5), 12)
        if not close or not far:
            continue
        ids = close + far
        order = np.argsort(ids)
        lengths.append(len(ids))
        positives.append(len(close))
        positions.extend(subset[np.asarray(ids)[order]])
        labels.extend(order < len(close))
        sites.extend([i] * len(ids))
        null.extend([other[i]] * len(ids))
    return {"positions": np.asarray(positions, dtype="i2"), "site": np.asarray(sites, dtype="i2"),
            "null": np.asarray(null, dtype="i2"), "labels": np.asarray(labels, dtype="i1"),
            "lengths": np.asarray(lengths, dtype="i2"), "npos": np.asarray(positives, dtype="i2"),
            "atoms": np.asarray(len(group)), "candidates": subset.astype("i2"),
            "orbit": group.astype("i2"), "permutation": other.astype("i2")}


def rigid_selection(energy, modes, xyz, distances):
    """Select the eight native modes and energy-ranked, diverse RMSD-band poses."""
    if len(modes) < 8 or len(xyz) < 24:
        raise ValueError("Rigid training requires at least eight native modes and 24 positions")
    order = np.argsort(energy, kind="stable")
    ids = list(map(int, modes[:8]))
    for lo, hi in ((0., 1.25), (1.25, 2.), (2., 2.75), (2.75, 3.50)):
        candidates = [int(j) for j in order if lo <= distances[j] < hi and j not in ids]
        new, others = [], []
        for j in candidates:
            if len(new) == 4:
                break
            delta = np.square(xyz[ids + new] - xyz[j]).sum(-1).mean(-1)
            (new if delta.min() >= .60**2 else others).append(j)
        ids += (new + others)[:4]
    seen = set(ids)
    ids.extend([int(j) for j in order if j not in seen][:24 - len(ids)])
    if len(ids) != 24 or len(set(ids)) != 24:
        raise ValueError("Invalid rigid training pose selection")
    return np.asarray(ids)


def nearest_reference(xyz, reference, permutations):
    """Pick the first minimum-distance symmetry mapping without rigid alignment."""
    atoms = xyz.shape[1]
    sites = max(1, 131_072 // atoms)
    perm_batch = min(len(permutations), max(1, int(np.sqrt(sites))))
    pose_batch = max(1, sites // perm_batch)
    best = np.full(len(xyz), np.inf)
    chosen = np.zeros(len(xyz), dtype=np.intp)
    for start in range(0, len(permutations), perm_batch):
        alternatives = reference[permutations[start:start + perm_batch]]
        for offset in range(0, len(xyz), pose_batch):
            block = slice(offset, offset + pose_batch)
            delta = xyz[block, None, :, :] - alternatives[None, :, :, :]
            squared = np.einsum("pkni,pkni->pk", delta, delta)
            ids = squared.argmin(axis=1)
            errors = squared[np.arange(len(ids)), ids]
            better = errors < best[block]
            best[block] = np.where(better, errors, best[block])
            chosen[block] = np.where(better, start + ids, chosen[block])
    if not np.isfinite(best).all():
        raise ValueError("Nonfinite symmetry-aligned RMSD")
    return reference[permutations[chosen]], np.sqrt(best / atoms), chosen
