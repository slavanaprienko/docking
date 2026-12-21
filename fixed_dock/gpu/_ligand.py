"""Ligand-only CCD descriptors."""

from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path


ELEMENTS = ("C", "N", "O", "S", "P", "F", "CL", "BR", "I", "B", "SI", "SE")
METALS = {"MG", "MN", "ZN", "CA", "FE", "CU", "CO", "NI", "NA", "K"}
HALOGENS = {"F", "CL", "BR", "I"}
MAX_HEAVY_ATOMS = 512
MAX_MATCHES = 25_000
MAX_MAP_CELLS = 1_000_000
WORK_CELLS = 262_144
NEIGHBORS = ("C", "N", "O", "S", "P", "halogen", "other")
RING_SIZES = (3, 4, 5, 6, 7, 8)
NAMES = (
    *(f"element_{name.lower()}" for name in ELEMENTS),
    "element_other",
    "native_radius_over_2",
    "native_hydrophobic",
    "native_donor",
    "native_acceptor",
    "native_charge",
    "formal_charge_clipped",
    "positive_formal_charge",
    "negative_formal_charge",
    "ccd_aromatic",
    "aromatic",
    "hybrid_sp",
    "hybrid_sp2",
    "hybrid_sp3",
    "hybrid_other",
    "stereo_r",
    "stereo_s",
    "heavy_degree_over_6",
    "explicit_hydrogen_over_4",
    "terminal",
    "branch",
    "hetero_atom",
    "bond_order_sum_over_8",
    "neighbor_single_over_6",
    "neighbor_double_over_4",
    "neighbor_triple_over_2",
    "neighbor_aromatic_over_6",
    "neighbor_conjugated_over_6",
    *(f"neighbor_{name.lower()}_over_6" for name in NEIGHBORS),
    "in_ring",
    *(f"ring_size_{size}" for size in RING_SIZES),
    "ring_size_over_8",
    "ring_membership_over_4",
    "rotatable_degree_over_4",
    "neighbor_rotatable_degree_over_8",
    "rigid_fragment_fraction",
    "largest_rigid_fragment",
    "eccentricity_fraction",
    "mean_graph_distance_fraction",
    "graph_centroid",
    "one_shell_fraction",
    "two_shell_fraction",
    "three_shell_fraction",
    "symmetry_orbit_fraction",
    "symmetry_equivalent",
    "resonance_equivalent",
)


def _rows(block, category, fields):
    for record in block.find(category, list(fields)):
        yield [record.str(i) if record.has(i) else "" for i in range(len(fields))]


def _read_ccd(path):
    block = gemmi.cif.read(str(path)).sole_block()
    fields = (
        "atom_id",
        "type_symbol",
        "charge",
        "?pdbx_aromatic_flag",
        "?pdbx_stereo_config",
    )
    atoms = [
        (name, element.upper(), int(charge or 0), aromatic == "Y", stereo)
        for name, element, charge, aromatic, stereo in _rows(
            block, "_chem_comp_atom.", fields
        )
    ]
    if not atoms or len({record[0] for record in atoms}) != len(atoms):
        raise ValueError("CCD atom names must be present and unique")
    builder = Chem.RWMol()
    by_name = {}
    for index, (name, element, charge, _, _) in enumerate(atoms):
        atom = Chem.Atom("H" if element == "D" else element.capitalize())
        atom.SetFormalCharge(charge)
        if element == "D":
            atom.SetIsotope(2)
        atom.SetProp("ccd_name", name)
        builder.AddAtom(atom)
        by_name[name] = index
    orders = {
        "SING": (1, Chem.BondType.SINGLE),
        "DOUB": (2, Chem.BondType.DOUBLE),
        "TRIP": (3, Chem.BondType.TRIPLE),
        "AROM": (1, Chem.BondType.AROMATIC),
    }
    adjacency = [[] for _ in atoms]
    for a, b, order, aromatic in _rows(
        block,
        "_chem_comp_bond.",
        ("atom_id_1", "atom_id_2", "value_order", "?pdbx_aromatic_flag"),
    ):
        if (
            a not in by_name
            or b not in by_name
            or a == b
            or order.upper() not in orders
        ):
            raise ValueError("Invalid CCD bond")
        left, right = by_name[a], by_name[b]
        if builder.GetBondBetweenAtoms(left, right) is not None:
            raise ValueError("Duplicate CCD bond")
        degree, bond_type = orders[order.upper()]
        native_aromatic = aromatic == "Y" or bond_type == Chem.BondType.AROMATIC
        adjacency[left].append((right, degree, native_aromatic))
        adjacency[right].append((left, degree, native_aromatic))
        builder.AddBond(left, right, bond_type)
    graph = builder.GetMol()
    Chem.SanitizeMol(graph)
    settings = Chem.RemoveHsParameters()
    settings.removeIsotopes = True
    settings.removeDefiningBondStereo = True
    heavy = Chem.RemoveHs(graph, settings)
    expected = tuple(name for name, element, *_ in atoms if element not in {"H", "D"})
    if len(expected) > MAX_HEAVY_ATOMS:
        raise ValueError(f"CCD exceeds the {MAX_HEAVY_ATOMS}-heavy-atom encoding limit")
    observed = tuple(atom.GetProp("ccd_name") for atom in heavy.GetAtoms())
    if observed != expected or not observed or len(Chem.GetMolFrags(heavy)) != 1:
        raise ValueError("CCD must have one connected heavy graph in native atom order")
    tag = gemmi.cif.as_string(block.find_value("_fixed_dock_ligand.protonation") or "")
    if tag not in ("", "supplied"):
        raise ValueError("Unexpected native ligand protonation tag")
    return heavy, atoms, adjacency, by_name, tag == "supplied"


def _native(atoms, adjacency, supplied):
    """Native radius, hydrophobic, donor, acceptor and electrostatic flags."""
    elements = [atom[1] for atom in atoms]
    charges = [atom[2] for atom in atoms]
    aromatic = [atom[3] for atom in atoms]
    fixed = {
        "P": 1.92,
        "F": 1.49,
        "CL": 1.79,
        "BR": 1.91,
        "I": 2.04,
        "B": 1.73,
        "SI": 1.73,
        **dict.fromkeys(METALS, 1.26),
    }

    def multiple(i, symbol):
        return any(
            elements[j] == symbol and order >= 2 and not ar
            for j, order, ar in adjacency[i]
        )

    def resonance(i, j):
        if elements[i] in {"S", "P"}:
            return elements[j] == "N" and multiple(i, "O")
        return (
            elements[i] == "C"
            and not aromatic[i]
            and elements[j] in {"N", "O"}
            and (
                multiple(i, "O")
                or multiple(i, "S")
                or (elements[j] == "N" and multiple(i, "N"))
            )
        )

    def flags(i):
        element, charge = elements[i], charges[i]
        heavy = [
            (j, order, ar)
            for j, order, ar in adjacency[i]
            if elements[j] not in {"H", "D"}
        ]
        hydrogens = len(adjacency[i]) != len(heavy)
        polar_carbon = any(elements[j] != "C" for j, _, _ in heavy)
        conjugated = any(
            order == 1 and not ar and resonance(j, i) for j, order, ar in heavy
        )
        if element == "C":
            return (1.73 if polar_carbon else 1.76, not polar_carbon, False, False, 0.0)
        if element == "O":
            if supplied and not hydrogens and len(adjacency[i]) == 1:
                center = heavy[0][0]
                oxo, anions = 0, 0
                for j, order, ar in adjacency[center]:
                    if elements[j] == "O" and len(adjacency[j]) == 1 and not ar:
                        oxo += charges[j] == 0 and order == 2
                        anions += charges[j] == -1 and order == 1
                if oxo and anions:
                    if (
                        elements[center] == "N"
                        and charges[center] == 1
                        and oxo == anions == 1
                    ):
                        return 1.53, False, False, True, 0.0
                    if elements[center] in {"C", "P", "S"} and charges[center] == 0:
                        shared = {(2, 1): -0.20, (1, 2): -0.40}.get(
                            (oxo, anions), -0.30 if oxo == anions else None
                        )
                        if shared is not None:
                            return 1.53, False, False, True, shared
            if (
                supplied
                and hydrogens
                and any(
                    order == 1
                    and not ar
                    and elements[j] in {"C", "P", "S"}
                    and multiple(j, "O")
                    for j, order, ar in heavy
                )
            ):
                return 1.53, False, True, False, 0.0
            if charge < 0:
                return 1.53, False, False, True, -0.60
            return 1.53, False, hydrogens, True, 0.0
        if element in {"S", "SE"}:
            negative = supplied and charge < 0
            return (
                1.86,
                False,
                False,
                negative or (not aromatic[i] and len(adjacency[i]) <= 2),
                -0.60 if negative else 0.0,
            )
        if element != "N":
            return fixed.get(element, 1.73), element in HALOGENS, False, False, 0.0
        if supplied and charge < 0:
            return 1.61, False, hydrogens, True, -0.60
        amidine, shared = False, 0
        for j, _, _ in heavy:
            if elements[j] != "C" or aromatic[i] or aromatic[j]:
                continue
            nitrogens = [
                (k, order)
                for k, order, _ in adjacency[j]
                if elements[k] == "N" and not aromatic[k]
            ]
            if len(nitrogens) >= 2 and multiple(j, "N"):
                amidine = True
                if supplied and any(
                    charges[k] == 1 and order == 2 for k, order in nitrogens
                ):
                    shared = len(nitrogens)
        if shared in (2, 3):
            return 1.61, False, hydrogens, False, 0.65 / shared
        if (
            supplied
            and charge == 1
            and multiple(i, "O")
            and any(elements[j] == "O" and charges[j] == -1 for j, _, _ in heavy)
        ):
            return 1.61, False, False, False, 0.0
        if charge > 0 or (not supplied and amidine):
            return 1.61, False, hydrogens, False, 0.65
        sulfonamide = any(
            order == 1 and not ar and elements[j] == "S" and multiple(j, "O")
            for j, order, ar in heavy
        )
        if sulfonamide and hydrogens:
            return 1.61, False, True, False, 0.0
        alkyl = (
            not aromatic[i]
            and not conjugated
            and 0 < len(heavy) <= 3
            and all(
                order == 1 and elements[j] == "C" and not aromatic[j]
                for j, order, _ in heavy
            )
        )
        if not supplied and alkyl:
            return 1.61, False, True, False, 0.65
        acceptor = not (conjugated or (aromatic[i] and hydrogens))
        return 1.61, False, hydrogens, acceptor, 0.0

    return {
        i: flags(i) for i, element in enumerate(elements) if element not in {"H", "D"}
    }, resonance


def _symmetry_maps(graph):
    """Mirror RDKit CalcRMS matching, including relaxed terminal N/O bonds."""
    query = Chem.RWMol(graph)
    relaxed = set()
    single, double = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
    for center in graph.GetAtoms():
        terminal = {single: [], double: []}
        for bond in center.GetBonds():
            neighbor = bond.GetOtherAtom(center)
            order = bond.GetBondType()
            if (
                neighbor.GetDegree() == 1
                and neighbor.GetAtomicNum() in (7, 8)
                and order in terminal
            ):
                terminal[order].append((neighbor.GetIdx(), bond.GetIdx()))
        if all(terminal.values()):
            relaxed.update(terminal[single] + terminal[double])
    for atom, bond in sorted(relaxed):
        query.GetAtomWithIdx(atom).SetFormalCharge(0)
        query.ReplaceBond(bond, Chem.BondFromSmarts("-,="))
    size = graph.GetNumAtoms()
    limit = min(MAX_MATCHES, max(1, MAX_MAP_CELLS // size))
    matches = graph.GetSubstructMatches(
        query, uniquify=False, useChirality=False, maxMatches=limit + 1
    )
    if not matches:
        raise ValueError("CCD heavy graph did not match itself")
    return (
        np.asarray(matches[:limit], dtype=np.int32),
        len(matches) > limit,
        {atom for atom, _ in relaxed},
    )


@dataclass(frozen=True)
class Encoding:
    features: np.ndarray
    names: tuple[str, ...]
    bonds: np.ndarray
    symmetry_truncated: bool
    _maps: np.ndarray = field(repr=False)


def _checked_names(native_names, names):
    if names is None:
        return native_names
    if isinstance(names, (str, bytes)):
        raise ValueError("Requested names must be a sequence of heavy atom names")
    decoded = tuple(
        name.decode("ascii") if isinstance(name, bytes) else name for name in names
    )
    if (
        len(decoded) != len(native_names)
        or not all(isinstance(name, str) for name in decoded)
        or set(decoded) != set(native_names)
    ):
        raise ValueError(
            "Requested names must be a permutation of CCD heavy atom names"
        )
    return decoded


def encode(ccd_path, names=None):
    """Encode a connected ligand in native CCD heavy order or a requested permutation.

    Features use ligand connectivity and CCD annotations. Ideal and observed
    coordinates, ligand identifiers, receptor data and docking outcomes are
    excluded. Arrays are contiguous float32 features and int32 heavy bonds.
    """
    graph, atoms, adjacency, by_name, supplied = _read_ccd(Path(ccd_path))
    native_names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
    ordered_names = _checked_names(native_names, names)
    if ordered_names != native_names:
        native_index = {name: i for i, name in enumerate(native_names)}
        graph = Chem.RenumberAtoms(
            graph, [native_index[name] for name in ordered_names]
        )
    maps, truncated, relaxed = _symmetry_maps(graph)
    native, resonance = _native(atoms, adjacency, supplied)
    count = len(ordered_names)
    atoms_orig = [by_name[name] for name in ordered_names]
    bonds = np.asarray(
        sorted(
            tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
            for bond in graph.GetBonds()
        ),
        dtype=np.int32,
    ).reshape(-1, 2)
    degree = np.bincount(bonds.ravel(), minlength=count)
    neighbors = np.zeros((count, count), dtype=bool)
    neighbors[bonds[:, 0], bonds[:, 1]] = True
    neighbors |= neighbors.T
    graph_distance = shortest_path(
        csr_matrix(neighbors), directed=False, unweighted=True
    )
    diameter = max(1.0, float(graph_distance.max()))
    eccentricity = graph_distance.max(axis=1) / diameter
    mean_distance = graph_distance.mean(axis=1) / diameter
    centroid = np.isclose(mean_distance, mean_distance.min(), rtol=0.0, atol=1e-12)
    ring_sizes = [[] for _ in ordered_names]
    for ring in graph.GetRingInfo().AtomRings():
        for index in ring:
            ring_sizes[index].append(len(ring))
    rotors = np.zeros(count, dtype=int)
    rigid = neighbors.copy()
    for i, j in bonds:
        raw_i, raw_j = atoms_orig[i], atoms_orig[j]
        _, order, aromatic = next(
            record for record in adjacency[raw_i] if record[0] == raw_j
        )
        rotating = (
            order == 1
            and (not aromatic or (atoms[raw_i][3] and atoms[raw_j][3]))
            and degree[i] > 1
            and degree[j] > 1
            and not graph.GetBondBetweenAtoms(int(i), int(j)).IsInRing()
            and not resonance(raw_i, raw_j)
            and not resonance(raw_j, raw_i)
        )
        if rotating:
            rigid[i, j] = rigid[j, i] = False
            rotors[i] += 1
            rotors[j] += 1
    _, fragments = connected_components(csr_matrix(rigid), directed=False)
    size = np.bincount(fragments)[fragments]
    largest = size.max()
    local_rotors = neighbors @ rotors
    shells = [(graph_distance == d).sum(axis=1) / max(1, count - 1) for d in (1, 2, 3)]

    rows = []
    hybrid_kinds = (
        Chem.HybridizationType.SP,
        Chem.HybridizationType.SP2,
        Chem.HybridizationType.SP3,
    )
    for i, raw in enumerate(atoms_orig):
        _, element, charge, ccd_aromatic, stereo = atoms[raw]
        atom = graph.GetAtomWithIdx(i)
        hybrid = atom.GetHybridization()
        radius, hydrophobic, donor, acceptor, partial_charge = native[raw]
        vicinity = [atoms[atoms_orig[j]][1] for j in np.flatnonzero(neighbors[i])]
        composition = [vicinity.count(symbol) for symbol in NEIGHBORS[:5]]
        composition.append(sum(symbol in HALOGENS for symbol in vicinity))
        composition.append(len(vicinity) - sum(composition))
        orbital = [bond.GetBondTypeAsDouble() for bond in atom.GetBonds()]
        explicit_h = len(adjacency[raw]) - degree[i]
        ring = ring_sizes[i]
        orbit = len(np.unique(maps[:, i]))
        rows.append(
            (
                *(element == symbol for symbol in ELEMENTS),
                element not in ELEMENTS,
                radius / 2.0,
                hydrophobic,
                donor,
                acceptor,
                partial_charge,
                min(2, max(-2, charge)) / 2.0,
                charge > 0,
                charge < 0,
                ccd_aromatic or any(ar for _, _, ar in adjacency[raw]),
                atom.GetIsAromatic(),
                *(hybrid == kind for kind in hybrid_kinds),
                hybrid not in hybrid_kinds,
                stereo == "R",
                stereo == "S",
                min(degree[i], 6) / 6.0,
                min(explicit_h, 4) / 4.0,
                degree[i] == 1,
                degree[i] >= 3,
                element != "C",
                min(sum(orbital), 8.0) / 8.0,
                min(orbital.count(1.0), 6) / 6.0,
                min(orbital.count(2.0), 4) / 4.0,
                min(orbital.count(3.0), 2) / 2.0,
                min(orbital.count(1.5), 6) / 6.0,
                min(sum(b.GetIsConjugated() for b in atom.GetBonds()), 6) / 6.0,
                *(min(value, 6) / 6.0 for value in composition),
                bool(ring),
                *(ring_size in ring for ring_size in RING_SIZES),
                min(min(ring, default=0), 8) / 8.0,
                min(len(ring), 4) / 4.0,
                min(rotors[i], 4) / 4.0,
                min(local_rotors[i], 8) / 8.0,
                size[i] / count,
                size[i] == largest,
                eccentricity[i],
                mean_distance[i],
                centroid[i],
                *(shell[i] for shell in shells),
                min(np.log2(orbit), 6.0) / 6.0,
                orbit > 1,
                i in relaxed,
            )
        )
    features = np.asarray(rows, dtype=np.float32)
    if features.shape != (count, len(NAMES)) or not np.isfinite(features).all():
        raise ValueError("Invalid ligand feature dimensions or values")
    return Encoding(features, ordered_names, bonds, truncated, maps)
