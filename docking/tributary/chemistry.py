"""Perceive a single input. No corpus statistics, database lookup or conformer library."""

from dataclasses import dataclass
from io import BytesIO
import json
import math

import numpy as np
from rdkit import Chem

# Keep the order synchronized with native/chemistry.hpp. Distinguish burial of
# polar-bonded carbons and local charge from generic hydrophobic contact.
KINDS = (
    "C",
    "ar",
    "Cp",
    "N",
    "NH",
    "Na",
    "N+",
    "O",
    "OH",
    "O-",
    "S",
    "P",
    "X",
    "F",
    "M",
    "NHx",
    "So",
)
K = {symbol: index for index, symbol in enumerate(KINDS)}
RESIDUES = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
RES = {a: i for i, a in enumerate(RESIDUES)}
METALS = frozenset("ZN MG CA FE MN CO NA K CU NI CD HG SR BA LI YB ZR V".split())


def box_vectors(raw):
    arr = np.asarray(json.loads(raw), dtype=np.float64)
    if arr.shape != (2, 3) or not np.isfinite(arr).all() or np.any(arr[1] <= 0):
        raise ValueError("Expected a finite center and three positive box lengths")
    if np.max(arr[1]) > 60:
        raise ValueError("Choose a known pocket with edges at most 60 angstroms")
    return arr


def protein_kind(element, res, atom):
    if element in METALS:
        return "M"
    if element == "C":
        if atom == "C" or (res, atom) in {
            ("GLU", "CD"),
            ("GLN", "CD"),
            ("ASP", "CG"),
            ("ASN", "CG"),
            ("ARG", "CZ"),
        }:
            return "Cp"
        if res in ("TYR", "PHE", "HIS", "TRP") and atom not in ("CA", "CB"):
            return "ar"
        return "C"
    if element == "N":
        if atom == "N":
            return "N" if res == "PRO" else "NH"
        if res in ("ARG", "LYS"):
            return "N+"
        if res in ("HIS", "HID", "HIE"):
            return "NHx"
        return "NH"
    if element == "O":
        if (
            atom == "OXT"
            or (res == "ASP" and atom.startswith("OD"))
            or (res == "GLU" and atom.startswith("OE"))
        ):
            return "O-"
        if atom in ("OG", "OG1", "OH"):
            return "OH"
        return "O"
    if element in ("S", "SE"):
        return "S"
    if element in ("CL", "BR", "I"):
        return "X"
    return {"P": "P", "F": "F", "B": "Cp", "SI": "C"}.get(element)


def receptor(raw, box):
    center, size = box
    span = size * 0.5 + 13.0
    rows, seen, residues = [], set(), {}
    for line in raw.decode("ascii", errors="replace").splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        res, atom, element = (
            line[17:20].strip(),
            line[12:16].strip(),
            line[76:78].strip().upper(),
        )
        if res in ("HOH", "DOD", "WAT", "H2O"):
            continue
        if not element:
            element = atom.lstrip("0123456789")[:1].upper()
            if res in METALS and line.startswith("HETATM"):
                element = res
        if element in ("H", "D", "T"):
            continue
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        if not all(map(math.isfinite, xyz)):
            raise ValueError("Non-finite protein coordinates")
        if any(abs(xyz[i] - center[i]) > span[i] for i in range(3)):
            continue
        residue = line[21:27], res
        if (residue, atom) in seen or line[16] not in " A1":
            continue
        seen.add((residue, atom))
        kind = protein_kind(element, res, atom)
        if kind is None:
            raise ValueError(f"Unsupported protein element {element!r}")
        rows.append(
            [
                *xyz,
                K[kind],
                RES.get(res, len(RES)),
                int(atom in ("N", "C", "CA", "O", "OXT")),
                residues.setdefault(residue, len(residues)),
                int(line.startswith("HETATM")),
            ]
        )
    if not rows:
        raise ValueError("No protein atoms near the box")
    return np.asarray(rows, dtype=np.float64)


def ligand_kind(a):
    z, charge, h = a.GetAtomicNum(), a.GetFormalCharge(), a.GetTotalNumHs()
    if z == 6:
        if a.GetIsAromatic():
            return "ar"
        return (
            "Cp"
            if any(b.GetAtomicNum() in (7, 8, 15, 16) for b in a.GetNeighbors())
            else "C"
        )
    if z == 7:
        if charge > 0:
            return "N+"
        if h:
            return (
                "NH"
                if a.GetIsAromatic() or any(amide(b) for b in a.GetBonds())
                else "NHx"
            )
        if a.GetDegree() == 3 and any(b.GetIsConjugated() for b in a.GetBonds()):
            return "N"
        return "Na"
    if z == 8:
        return "O-" if charge < 0 else ("OH" if h else "O")
    if z == 16:
        return "So" if a.GetDegree() > 2 else "S"
    try:
        return {5: "Cp", 9: "F", 14: "C", 15: "P", 17: "X", 34: "S", 35: "X", 53: "X"}[
            z
        ]
    except KeyError:
        raise ValueError(f"Unsupported query element {a.GetSymbol()}") from None


def amide(bond):
    # Keep peptide and related amidic bonds planar. Sulfonamide torsions are free.
    for n, c in (
        (bond.GetBeginAtom(), bond.GetEndAtom()),
        (bond.GetEndAtom(), bond.GetBeginAtom()),
    ):
        if (
            n.GetAtomicNum() == 7
            and c.GetAtomicNum() == 6
            and any(
                b.GetBondTypeAsDouble() == 2
                and b.GetOtherAtom(c).GetAtomicNum() in (7, 8, 16)
                for b in c.GetBonds()
            )
        ):
            return True
    return False


def rotors(mol, edges, distance):
    """Direct every acyclic hinge away from one central atom."""
    root = int(np.argmin(distance.sum(axis=0)))
    out = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (
            bond.IsInRing()
            or bond.GetBondTypeAsDouble() != 1
            or min(len(edges[u]), len(edges[v])) < 2
        ):
            continue
        if amide(bond):
            continue
        if distance[root, u] > distance[root, v]:
            u, v = v, u
        left, right = mol.GetAtomWithIdx(u), mol.GetAtomWithIdx(v)
        if any(
            a.GetHybridization() == Chem.HybridizationType.SP for a in (left, right)
        ):
            continue
        moving = np.flatnonzero(distance[v] < distance[u]).tolist()
        # Twofold conjugated, otherwise threefold staggered or sixfold aryl-sp3.
        ns = sum(
            a.GetHybridization() == Chem.HybridizationType.SP2 for a in (left, right)
        )
        periodicity = (3, 6, 2)[ns]
        i = max((x for x in edges[u] if x != v), key=lambda x: len(edges[x]))
        j = max((x for x in edges[v] if x != u), key=lambda x: len(edges[x]))
        out.append([u, v, i, j, periodicity, *moving])
    return sorted(out, key=lambda x: distance[root, x[0]])


def identities(mol, limit=256):
    """Automorphisms for pose distances, including tetrahedral and double-bond stereo."""
    maps = mol.GetSubstructMatches(
        mol, uniquify=False, useChirality=True, maxMatches=limit
    )
    if not maps:
        raise ValueError("Cannot map the query to itself")
    return [list(m) for m in maps]


@dataclass
class System:
    mol: Chem.Mol
    box: np.ndarray
    protein: np.ndarray
    ligand: np.ndarray
    edges: list
    hinges: list
    symmetry: list

    def native(self):
        from . import _rill

        return _rill.Pocket(
            self.box, self.protein, self.ligand, self.edges, self.hinges, self.symmetry
        )


def prepare(pdb, sdf, box_json):
    box = box_vectors(box_json)
    reader = Chem.ForwardSDMolSupplier(BytesIO(sdf), removeHs=False)
    m = next(reader, None)
    if m is None or next(reader, None) is not None or not m.GetNumConformers():
        raise ValueError("Expected one readable query conformer")
    mol = Chem.RemoveAllHs(m)
    if not mol.GetConformer().Is3D() or not (3 <= mol.GetNumAtoms() <= 160):
        raise ValueError("Expected a 3D conformer with 3 to 160 heavy atoms")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Provide a connected query ligand")
    xyz = mol.GetConformer().GetPositions()
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite query coordinates")
    edges = [[a.GetIdx() for a in b.GetNeighbors()] for b in mol.GetAtoms()]
    distance = Chem.GetDistanceMatrix(mol)
    hinges = rotors(mol, edges, distance)
    types = [K[ligand_kind(a)] for a in mol.GetAtoms()]
    # Put the ligand in its own frame. The SDF origin carries no site information.
    ligand = np.column_stack((xyz - xyz.mean(axis=0), types))
    return System(mol, box, receptor(pdb, box), ligand, edges, hinges, identities(mol))
