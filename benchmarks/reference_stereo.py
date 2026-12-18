"""Check tetrahedral geometry of an ideal CCD against deposited ligand copies."""

import argparse
import json
from pathlib import Path
import sys

import gemmi
import numpy as np
from rdkit import Chem

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_reference import deposited_poses
from run import place, read_ccd, read_ccd_block, rows

MIN_NORMALIZED_VOLUME = .10
MIN_CENTER_WEIGHT = .02
MAX_GRAPH_MATCHES = 4096
NO_CENTER = "no_assessable_center"


def heavy(molecule):
    options = Chem.RemoveHsParameters()
    options.removeIsotopes = True
    options.removeDefiningBondStereo = True
    result = Chem.RemoveHs(molecule, options)
    if result.GetNumAtoms() != molecule.GetNumHeavyAtoms():
        raise ValueError("Could not remove all hydrogens from the CCD graph")
    return result


def names(molecule):
    labels = tuple(atom.GetProp("ccd_name") for atom in molecule.GetAtoms())
    if not labels or any(not label for label in labels) or len(set(labels)) != len(labels):
        raise ValueError("Expected unique nonempty CCD heavy atom names")
    return labels


def topology(molecule):
    """Leave chemistry intact while omitting stereochemical mapping constraints."""
    graph = Chem.Mol(molecule)
    graph.RemoveAllConformers()
    Chem.RemoveStereochemistry(graph)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(0)
    return graph


def resonance_equivalent(atom, neighbors):
    """Avoid treating interchangeable terminal resonance sites as stereoligands."""
    for element in (7, 8, 16):
        terminal = [other for other in neighbors if other.GetAtomicNum() == element
                    and other.GetDegree() == 1]
        if len(terminal) < 2:
            continue
        edges = [atom.GetOwningMol().GetBondBetweenAtoms(atom.GetIdx(), other.GetIdx())
                 for other in terminal]
        if ({edge.GetBondTypeAsDouble() for edge in edges} == {1., 2.}
                and any(other.GetFormalCharge() < 0 for other in terminal)):
            return True
    return False


def centers(graph, labels):
    result = []
    for stereo in Chem.FindPotentialStereo(graph, cleanIt=True, flagPossible=True):
        if stereo.type != Chem.StereoType.Atom_Tetrahedral:
            continue
        center = int(stereo.centeredOn)
        atom = graph.GetAtomWithIdx(center)
        neighbors = list(atom.GetNeighbors())
        if len(neighbors) not in (3, 4) or resonance_equivalent(atom, neighbors):
            continue
        adjacent = tuple(sorted((other.GetIdx() for other in neighbors), key=labels.__getitem__))
        result.append((center, adjacent))
    return sorted(result, key=lambda pair: labels[pair[0]])


def orientation(xyz, index, neighbors):
    """Measure the signed orientation of normalized, named heavy bond vectors."""
    vectors = xyz[list(neighbors)] - xyz[index]
    lengths = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths < .35) or np.any(lengths > 4.5):
        return {"status": "unknown", "reason": "missing_or_unphysical_bond_geometry", "volume": None}
    unit = vectors / lengths[:, None]
    if np.any((unit @ unit.T)[np.triu_indices(len(unit), 1)] > .95):
        return {"status": "ambiguous", "reason": "nearly_coincident_bond_directions", "volume": None}
    if len(unit) == 3:
        volume = float(np.linalg.det(unit))
    else:
        volume = float(np.linalg.det(unit[:3] - unit[3]) / 4.)
    if abs(volume) < MIN_NORMALIZED_VOLUME:
        return {"status": "ambiguous", "reason": "nearly_planar", "volume": volume}
    if len(unit) == 4:
        barycentric = np.linalg.solve(np.vstack((unit.T, np.ones(4))), [0., 0., 0., 1.])
        if np.min(barycentric) < MIN_CENTER_WEIGHT:
            return {"status": "ambiguous", "reason": "center_not_inside_neighbor_tetrahedron", "volume": volume}
    return {"status": "assigned", "volume": volume}


def atom_mappings(query, reference, query_labels, reference_labels):
    if (query.GetNumAtoms() != reference.GetNumAtoms()
            or Chem.MolToSmiles(query, isomericSmiles=True) != Chem.MolToSmiles(reference, isomericSmiles=True)):
        raise ValueError("Query and reference CCDs describe different heavy-atom graphs")
    if set(query_labels) == set(reference_labels):
        index = {label: i for i, label in enumerate(reference_labels)}
        mapping = tuple(index[label] for label in query_labels)
        # Names alone are insufficient if two CCDs use them for different topology.
        if (all(query.GetAtomWithIdx(i).GetAtomicNum() == reference.GetAtomWithIdx(j).GetAtomicNum()
                and query.GetAtomWithIdx(i).GetFormalCharge() == reference.GetAtomWithIdx(j).GetFormalCharge()
                and query.GetAtomWithIdx(i).GetIsotope() == reference.GetAtomWithIdx(j).GetIsotope()
                for i, j in enumerate(mapping))
                and all((other := reference.GetBondBetweenAtoms(mapping[edge.GetBeginAtomIdx()],
                                                                mapping[edge.GetEndAtomIdx()])) is not None
                        and other.GetBondType() == edge.GetBondType()
                        for edge in query.GetBonds())):
            return (mapping,), "ccd_names"
    matches = reference.GetSubstructMatches(query, uniquify=False, useChirality=False,
                                             maxMatches=MAX_GRAPH_MATCHES)
    if len(matches) == MAX_GRAPH_MATCHES:
        return (), "graph_mapping_limit"
    if not matches:
        return (), "unknown"
    return matches, "heavy_graph"


def overall_status(values):
    for status in ("opposite", "ambiguous", "unknown", "agreement"):
        if status in values:
            return status
    return NO_CENTER


def compare_stereo(query, reference):
    """Compare named tetrahedral geometries without using CIP label agreement."""
    query_labels, reference_labels = names(query), names(reference)
    q_graph, r_graph = topology(query), topology(reference)
    mappings, basis = atom_mappings(q_graph, r_graph, query_labels, reference_labels)
    sites = centers(q_graph, query_labels)
    q_xyz = query.GetConformer().GetPositions() if query.GetNumConformers() else None
    r_xyz = reference.GetConformer().GetPositions() if reference.GetNumConformers() else None
    output = []
    for index, bonds in sites:
        data = {"query_atom": query_labels[index], "query_neighbors": [query_labels[i] for i in bonds]}
        if not mappings or q_xyz is None or r_xyz is None:
            output.append(dict(data, status="unknown", reason="graph_mapping_or_coordinates_unavailable"))
            continue
        start = orientation(q_xyz, index, bonds)
        possibilities = []
        for mapping in mappings:
            center = mapping[index]
            neighbors = tuple(mapping[i] for i in bonds)
            other = orientation(r_xyz, center, neighbors)
            if start["status"] == other["status"] == "assigned":
                status = "agreement" if np.sign(start["volume"]) == np.sign(other["volume"]) else "opposite"
            elif "unknown" in (start["status"], other["status"]):
                status = "unknown"
            else:
                status = "ambiguous"
            possibilities.append((status, reference_labels[center], tuple(reference_labels[i] for i in neighbors),
                                  other["volume"], other.get("reason", "")))
        statuses = {p[0] for p in possibilities}
        status = next(iter(statuses)) if len(statuses) == 1 else "ambiguous"
        matches = [{"status": value, "reference_atom": atom, "reference_neighbors": list(neighbors),
                    "volume": volume, **({"reason": reason} if reason else {})}
                   for value, atom, neighbors, volume, reason in sorted(set(possibilities),
                                                                       key=lambda p: (p[0], p[1], p[2]))]
        output.append(dict(data, status=status, query_geometry=start, reference_mappings=matches))
    return dict(status=overall_status([row["status"] for row in output]), mapping_basis=basis,
                graph_mappings=len(mappings), centers=output)


def ranked_poses(path, query):
    """Map each model to exactly one copy of the CCD heavy-atom graph."""
    block = gemmi.cif.read_file(str(path)).sole_block()
    expected = dict(zip(names(query), (a.GetSymbol().upper() for a in query.GetAtoms()), strict=True))
    fields = ["label_atom_id", "pdbx_PDB_model_num", "Cartn_x", "Cartn_y", "Cartn_z"]
    typed = bool(block.find_values("_atom_site.type_symbol"))
    if typed:
        fields.append("type_symbol")
    models = {}
    for label, model, x, y, z, *element in rows(block, "_atom_site.", fields):
        number = int(model)
        if number <= 0:
            raise ValueError("Pose model numbers must be positive")
        coords = models.setdefault(number, {})
        symbol = element[0].upper() if typed else None
        if label not in expected and symbol in ("H", "D", "T"):
            continue
        if label not in expected or (typed and symbol != expected[label]):
            raise ValueError(f"Unexpected atom or element {label} in pose model {number}")
        if label in coords:
            raise ValueError(f"Duplicate heavy atom {label} in pose model {number}")
        point = tuple(map(float, (x, y, z)))
        if not np.isfinite(point).all():
            raise ValueError(f"Nonfinite coordinates for {label} in pose model {number}")
        coords[label] = point
    if not models:
        raise ValueError("No ranked poses in supplied file")
    for number, coords in sorted(models.items()):
        missing = expected.keys() - coords.keys()
        if missing:
            raise ValueError(f"Missing heavy atoms in pose model {number} including {min(missing)}")
        yield number, place(query, [coords[label] for label in expected])


def inspect(structure, component, label_asym_id, auth_seq_id=None, ins_code="", query=None, poses=None):
    if ins_code and auth_seq_id is None:
        raise ValueError("--ins-code requires --auth-seq-id")
    experimental = gemmi.cif.read_file(str(structure)).sole_block()
    block = gemmi.cif.read_file(str(component)).sole_block()
    code = gemmi.cif.as_string(block.find_value("_chem_comp.id") or block.name)
    reference = heavy(read_ccd_block(block)[0])
    start = read_ccd(query)[0] if query is not None else read_ccd_block(block)[0]
    initial = heavy(start)
    reference_error = None
    try:
        refs, incomplete = deposited_poses(experimental, reference, code, label_asym_id, auth_seq_id, ins_code)
    except ValueError as error:
        if not str(error).startswith("No complete ligand alternative"):
            raise
        refs, incomplete = {}, {}
        reference_error = {"status": "unknown", "reason": str(error)}
    supplied = list(ranked_poses(poses, initial)) if poses is not None else []
    return {
        "entry": experimental.name, "component": code, "label_asym_id": label_asym_id,
        "auth_seq_id": auth_seq_id, "ins_code": ins_code,
        "references": {alt: {"ideal": compare_stereo(initial, target),
                             "poses": [dict(rank=i, model=model, **compare_stereo(pose, target))
                                       for i, (model, pose) in enumerate(supplied, 1)]}
                       for alt, target in refs.items()},
        "incomplete_references": {alt: {"status": "unknown", **detail} for alt, detail in incomplete.items()},
        **({"reference_error": reference_error} if reference_error else {}),
        "limitations": [
            "Assesses graph-distinguishable tetrahedral centers using named heavy-bond geometry.",
            "This is a geometric preflight. It does not certify CIP labels, absolute experimental "
            "assignment, axial or double-bond stereo, or centers dependent on remote stereochemistry.",
            "Nearly planar, poorly specified and nonunique assignments may remain inconclusive.",
        ],
        "minimum_absolute_normalized_volume": MIN_NORMALIZED_VOLUME,
        "minimum_four_neighbor_center_weight": MIN_CENTER_WEIGHT,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure", required=True, type=Path, help="Experimental PDBx/mmCIF deposition")
    parser.add_argument("--component", required=True, type=Path, help="CCD for the observed ligand")
    parser.add_argument("--label-asym-id", "--ligand-chain", required=True, help="Deposited ligand label chain")
    parser.add_argument("--auth-seq-id", help="Author residue number for a ligand instance")
    parser.add_argument("--ins-code", default="", help="Insertion code for the ligand instance")
    parser.add_argument("--query", type=Path, help="Prepared docking ligand CCD if different")
    parser.add_argument("--poses", type=Path, help="Optional ranked Fixed Dock pose mmCIF")
    args = parser.parse_args()
    try:
        result = inspect(**vars(args))
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
