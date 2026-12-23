"""Condition flexible query conformers on compatible distant site scaffolds."""

from itertools import combinations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from scipy.spatial.distance import cdist

from . import grapnel, weft


def indexed_maps(mappings, names, points):
    """Recover exact marker atom indices for Grapnel's named coordinates."""
    by_name = {name: i for i, name in enumerate(names)}
    marker_index = {tuple(point): i for i, point in enumerate(points)}
    result = []
    seen = set()
    for _, mapping in mappings:
        indexed = {by_name[name]: marker_index[tuple(position)] for name, position in mapping}
        key = tuple(sorted(indexed.items()))
        if len(indexed) != len(mapping) or len(set(indexed.values())) != len(indexed) or key in seen:
            continue
        result.append(indexed)
        seen.add(key)
    return result


def joint_mapping(left, right, topological, lower, upper, points):
    """Merge two assignments only when both add physically reachable atoms."""
    shared = left.keys() & right.keys()
    if any(left[atom] != right[atom] for atom in shared):
        return None
    first, second = sorted(left.keys() - right.keys()), sorted(right.keys() - left.keys())
    if len(first) < 3 or len(second) < 3:
        return None
    merged = left | right
    if len(set(merged.values())) != len(merged):
        return None
    cross = np.ix_(first, second)
    separation = float(np.median(topological[cross]))
    if separation < 4:
        return None
    distance = cdist(points[[left[i] for i in first]], points[[right[i] for i in second]])
    # Triangle-smoothed distance bounds include local stereochemical geometry
    # and graph reachability. Tolerate modest analog substitutions at the site.
    excess = np.maximum(0., np.maximum(lower[cross] - distance, distance - upper[cross]))
    violation = float(np.sqrt(np.square(excess).mean()))
    if excess.max() > .65 or violation > .25:
        return None
    return merged, separation, violation


def diverse(candidate, selected, points):
    for other in selected:
        shared = sorted(candidate.keys() & other.keys())
        if len(shared) < .8 * min(len(candidate), len(other)):
            continue
        a = points[[candidate[i] for i in shared]]
        b = points[[other[i] for i in shared]]
        if weft.rmsd(a, b) < .85:
            return False
    return True


def mappings(query, names, points, elements):
    """Combine two or three compatible scaffold islands before embedding."""
    points = np.asarray(points, dtype=float)
    elements = np.asarray(elements, dtype=int)
    ordinary = grapnel.mappings(query, names, points, elements)
    expanded = grapnel.mappings(query, names, points, elements, maximum=32, minimum_atoms=4, spread=True)
    inventory = indexed_maps([*ordinary, *expanded], names, points)
    details = dict(ordinary_mappings=len(ordinary), diverse_mappings=len(inventory),
                   compatible_pairs=0, compatible_triples=0, joint_mappings=0, plan=[])
    if len(inventory) < 2:
        details["plan"] = [dict(kind="ordinary", mapped_atoms=len(mapping)) for _, mapping in ordinary]
        return ordinary, details
    try:
        bounds = rdDistGeom.GetMoleculeBoundsMatrix(query)
    except (RuntimeError, ValueError):
        details["plan"] = [dict(kind="ordinary", mapped_atoms=len(mapping)) for _, mapping in ordinary]
        return ordinary, details
    lower, upper = np.minimum(bounds, bounds.T), np.maximum(bounds, bounds.T)
    topological = Chem.GetDistanceMatrix(query)
    query_elements = np.array([atom.GetAtomicNum() for atom in query.GetAtoms()])
    proposals = {}

    def add(merged, separation, violation, source_ids):
        key = tuple(sorted(merged.items()))
        query_ids, marker_ids = zip(*key, strict=True)
        mismatch = float(np.mean(query_elements[list(query_ids)] != elements[list(marker_ids)]))
        # Coverage dominates, with modest preferences for chemically exact
        # assignments and feasible distances between the scaffold islands.
        quality = len(merged) * (1. - .35 * mismatch) + .15 * separation - 4. * violation - .05 * sum(source_ids)
        proposal = dict(mapping=merged, quality=quality, islands=len(source_ids), sources=source_ids,
                        separation_bonds=separation, distance_bound_error_A=violation)
        if key not in proposals or quality > proposals[key]["quality"]:
            proposals[key] = proposal

    for i, j in combinations(range(len(inventory)), 2):
        joined = joint_mapping(inventory[i], inventory[j], topological, lower, upper, points)
        if joined is not None:
            details["compatible_pairs"] += 1
            add(*joined, (i, j))
    # A third remote island may constrain the remaining linker. Restrict this
    # extension to the strongest pairs so preparation cost stays bounded.
    pairs = sorted(proposals.values(), key=lambda item: -item["quality"])[:8]
    for pair in pairs:
        for j, mapping in enumerate(inventory):
            if j in pair["sources"]:
                continue
            joined = joint_mapping(pair["mapping"], mapping, topological, lower, upper, points)
            if joined is not None:
                details["compatible_triples"] += 1
                merged, separation, violation = joined
                add(merged, min(separation, pair["separation_bonds"]),
                    max(violation, pair["distance_bound_error_A"]), (*pair["sources"], j))

    selected = []
    joint = []
    for proposal in sorted(proposals.values(), key=lambda item: -item["quality"]):
        mapping = proposal["mapping"]
        if not diverse(mapping, selected, points):
            continue
        selected.append(mapping)
        info = {key: value for key, value in proposal.items() if key not in ("mapping", "sources")}
        info.update(kind="joint", mapped_atoms=len(mapping))
        joint.append(((16, [(names[i], points[j].tolist()) for i, j in sorted(mapping.items())]), info))
        if len(joint) == 3:
            break
    details["joint_mappings"] = len(joint)
    singles = [(item, dict(kind="ordinary", mapped_atoms=len(item[1]))) for item in ordinary]
    # Match Weft's six-map embedding budget. Keep ordinary mappings among
    # the proposals so an overly constrained joint map cannot consume it all.
    combined = []
    for i in range(max(len(joint), len(singles))):
        if i < len(joint):
            combined.append(joint[i])
        if i < len(singles):
            combined.append(singles[i])
    if not combined:
        return [], details
    details["plan"] = [info for _, info in combined]
    return [item for item, _ in combined], details


def add_conformers(ligand, destination, points, elements, *, seed=17, limit=4):
    """Write independent Loom-conditioned alternates with Weft's geometry checks."""
    diagnostics = {}

    def build(query, names, marker, marker_elements):
        selected, details = mappings(query, names, marker, marker_elements)
        diagnostics.update(details)
        return selected

    receipt = weft.add_conformers(ligand, destination, points, elements, seed=seed, limit=limit,
                                  mapping_builder=build)
    receipt["loom"] = diagnostics
    for selected in receipt["selected"]:
        selected["constraint_kind"] = diagnostics["plan"][selected["mapping"] - 1]["kind"]
    return receipt
