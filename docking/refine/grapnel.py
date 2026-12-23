"""Generate partial scaffold anchors from the permitted site atom cloud."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Lipinski, rdDetermineBonds
from scipy.spatial.distance import cdist

from . import rosette, shape_seeds


def fragment_sets(query, *, minimum_atoms=6, include_rigid=False):
    """Enumerate connected combinations of rigid fragments without a full MCS search."""
    cuts = [query.GetBondBetweenAtoms(a, b).GetIdx() for a, b in query.GetSubstructMatches(Lipinski.RotatableBondSmarts)]
    cut = Chem.FragmentOnBonds(query, cuts, addDummies=False) if cuts else query
    groups = Chem.GetMolFrags(cut, asMols=False, sanitizeFrags=False)
    owner = {atom: group for group, atoms in enumerate(groups) for atom in atoms}
    links = [set() for _ in groups]
    for bond in query.GetBonds():
        a, b = owner[bond.GetBeginAtomIdx()], owner[bond.GetEndAtomIdx()]
        if a != b:
            links[a].add(b)
            links[b].add(a)
    level = {frozenset((i,)) for i in range(len(groups))}
    choices = set()
    for _ in range(4):
        next_level = set()
        for group_set in sorted(level, key=lambda indices: tuple(sorted(indices))):
            atoms = tuple(sorted(atom for g in group_set for atom in groups[g]))
            if minimum_atoms <= len(atoms) <= 26:
                choices.add(atoms)
            if len(atoms) < 26:
                for neighbor in set().union(*(links[g] for g in group_set)) - group_set:
                    if len(atoms) + len(groups[neighbor]) <= 26:
                        next_level.add(group_set | {neighbor})
        level = next_level
    # Also retain the largest whole rigid fragment when it exceeds the cap.
    choices.update(tuple(sorted(group)) for group in groups if len(group) > 26)
    selected = sorted(choices, key=lambda atoms: (-len(atoms), atoms))[:96]
    if include_rigid:
        # For multi-fragment correspondence, keep small remote rigid groups
        # even if larger connected subgraphs occupy the usual inventory.
        selected.extend(tuple(sorted(group)) for group in groups
                        if len(group) >= minimum_atoms and tuple(sorted(group)) not in selected)
    return selected, owner


def pattern_for(query, atoms, *, relaxed=False):
    builder = Chem.RWMol()
    lookup = {}
    for i in atoms:
        atom = query.GetAtomWithIdx(i)
        ring = "R" if atom.IsInRing() else "!R"
        number = atom.GetAtomicNum()
        compatible = (6, 7, 8, 16) if atom.GetIsAromatic() else (7, 8, 16) if number in (7, 8, 16) else (
            9, 17, 35, 53) if number in (9, 17, 35, 53) else (number,)
        choices = compatible if relaxed else (number,)
        query_elements = ",".join(f"#{element}" for element in choices)
        lookup[i] = builder.AddAtom(Chem.AtomFromSmarts(f"[{query_elements};{ring}]"))
    for bond in query.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in lookup and b in lookup:
            builder.AddBond(lookup[a], lookup[b], Chem.BondType.SINGLE)
            builder.ReplaceBond(builder.GetNumBonds() - 1, Chem.BondFromSmarts("~"))
    return builder.GetMol()


def mappings(query, names, points, elements, *, maximum=8, minimum_atoms=6, spread=False):
    """Return several atom correspondences using inferred marker connectivity only."""
    reference = shape_seeds.cloud_molecule(points, elements)
    try:
        rdDetermineBonds.DetermineConnectivity(reference)
        reference.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(reference)
    except (RuntimeError, ValueError):
        return []
    subsets, owner = fragment_sets(query, minimum_atoms=minimum_atoms, include_rigid=spread)
    if not subsets:
        return []
    xyz = query.GetConformer().GetPositions()
    query_elements = np.array([atom.GetAtomicNum() for atom in query.GetAtoms()])
    points = np.asarray(points, dtype=float)
    qenv = rosette.neighborhoods(xyz, query_elements)
    renv = rosette.neighborhoods(points, np.asarray(elements))
    environment_cost = cdist(qenv, renv, "sqeuclidean")
    candidates = []
    for atoms in subsets:
        pattern = pattern_for(query, atoms)
        matches = reference.GetSubstructMatches(pattern, uniquify=False, maxMatches=48)
        if not matches and len(atoms) >= 8:
            matches = reference.GetSubstructMatches(pattern_for(query, atoms, relaxed=True),
                                                   uniquify=False, maxMatches=48)
        if not matches:
            continue
        ids = np.asarray(atoms)
        group = np.array([owner[i] for i in atoms])
        same_group = (group[:, None] == group[None, :]) & np.triu(np.ones((len(atoms), len(atoms)), bool), 1)
        source = cdist(xyz[ids], xyz[ids])
        for match in matches:
            target = points[np.asarray(match)]
            distance = cdist(target, target)
            mismatch = np.abs(distance - source)[same_group]
            geometry_cost = float(np.mean(np.square(mismatch))) if len(mismatch) else 0.
            if geometry_cost > .7:
                continue
            chemical_cost = float(np.mean(np.log1p(.6 * environment_cost[ids, np.asarray(match)])))
            element_cost = float(np.mean(query_elements[ids] != np.asarray(elements)[np.asarray(match)]))
            quality = len(atoms) / (1. + .5 * chemical_cost + 1.5 * geometry_cost + .5 * element_cost)
            candidates.append((quality, ids, target))
    candidates.sort(key=lambda item: -item[0])
    chosen = []
    def duplicate(ids, target):
        for _, prior_ids, prior_target in chosen:
            shared, ia, ib = np.intersect1d(ids, prior_ids, return_indices=True)
            if len(shared) >= .8 * min(len(ids), len(prior_ids)):
                rmsd = np.sqrt(np.square(target[ia] - prior_target[ib]).sum(1).mean())
                if rmsd < 1.:
                    return True
        return False

    if spread:
        # Include high-quality maps that reach new query regions first. The
        # ordinary ranked inventory below still supplies local alternatives.
        covered = set()
        for quality, ids, target in candidates:
            if len(set(ids) - covered) < 3 or duplicate(ids, target):
                continue
            chosen.append((quality, ids, target))
            covered.update(ids)
            if len(chosen) == maximum:
                break
    for quality, ids, target in candidates:
        if len(chosen) == maximum:
            break
        if not duplicate(ids, target):
            chosen.append((quality, ids, target))
    if not chosen:
        return []
    budget = min(24, 96 // len(chosen))
    return [(budget, [(names[i], xyz.tolist()) for i, xyz in zip(ids, target, strict=True)])
            for _, ids, target in chosen]
