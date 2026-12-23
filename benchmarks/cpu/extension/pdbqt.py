"""Shared Meeko atom-index mapping for CPU inference and isolated scoring."""

import math


def first_model(path):
    mapping, positions = {}, {}
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("REMARK INDEX MAP"):
            values = list(map(int, line.split()[3:]))
            if len(values) % 2:
                raise ValueError("Truncated PDBQT index map")
            for source, target in zip(values[::2], values[1::2], strict=True):
                if source in mapping and mapping[source] != target:
                    raise ValueError("Conflicting PDBQT atom index map")
                mapping[source] = target
        if line.startswith(("ATOM", "HETATM")):
            serial = int(line[6:11])
            xyz = [float(line[i:i + 8]) for i in (30, 38, 46)]
            if serial in positions or not all(map(math.isfinite, xyz)):
                raise ValueError("Duplicate or invalid PDBQT atom coordinates")
            positions[serial] = xyz
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("PDBQT atom map is not one-to-one")
    return mapping, positions


def index_map(path, atom_count):
    mapping, coordinates = first_model(path)
    if not all(i in mapping and mapping[i] in coordinates for i in range(1, atom_count + 1)):
        raise ValueError("Meeko PDBQT map omits a query atom")
    return mapping


def predicted_molecule(query, prepared, prediction):
    from rdkit import Chem

    molecule = Chem.MolFromMolFile(str(query))
    if molecule is None:
        raise ValueError("Invalid prepared query SDF")
    expected = index_map(prepared, molecule.GetNumAtoms())
    observed, positions = first_model(prediction)
    for i in range(1, molecule.GetNumAtoms() + 1):
        if observed and observed.get(i) != expected[i]:
            raise ValueError("Engine changed the Meeko atom index map")
        if expected[i] not in positions:
            raise ValueError("Engine omitted a mapped query atom")
        molecule.GetConformer().SetAtomPosition(i - 1, positions[expected[i]])
    return molecule
