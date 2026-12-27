"""Receptor-side electrostatic models. No ligand or pocket information here."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .prepare import digest, residues

# From the optional PDB2PQR installation. No force-field data are redistributed.
AMBER99 = "bed91fdc2f3555bcdccf9040ce6fe3d1638e39f038ba3dae9b678b3cc94ccf38"
STANDARD = "ALA ARG ASN ASP CYS GLN GLU GLY ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
TEMPLATES = (*STANDARD, "ASH", "GLH", "CYM", "CYX", "HIP", "HID", "HIE", "LYN")
SITE = {
    "ASP": ("OD1", "OD2"),
    "GLU": ("OE1", "OE2"),
    "HIS": ("ND1", "NE2"),
    "LYS": ("NZ",),
    "CYS": ("SG",),
    "TYR": ("OH",),
    "ARG": ("NE", "NH1", "NH2"),
}
FORMAL = {"ASP": -1, "GLU": -1, "LYS": 1, "ARG": 1}
ALT = {"ASP": "ASH", "GLU": "GLH", "LYS": "LYN", "CYS": "CYM", "HIS": "HIP"}
PH = 7.4


def hydrogen_parent(h, heavy):
    """Resolve AMBER hydrogen names without depending on atom record order."""
    if h == "H":
        return "N"
    # e.g. HD21 -> ND2 in Asn, HD21 -> CD2 in Leu, HB3 -> CB.
    for label in (h[1:], h[1:-1]):
        candidates = [el + label for el in "CNOS" if el + label in heavy]
        if len(candidates) == 1:
            return candidates[0]
    raise ValueError(f"Cannot assign {h} to {sorted(heavy)}")


@lru_cache
def templates(path):
    data = Path(path).read_bytes()
    if digest(data) != AMBER99:
        raise ValueError("Unexpected AMBER.DAT. Use the PDB2PQR 3.8.0 table")
    tables = defaultdict(dict)
    for row in data.decode().splitlines():
        item = row.split()
        if item and item[0] in TEMPLATES:
            key, atom, value = item[:3]
            tables[key][atom] = float(value)
    collapsed = {}
    for code in TEMPLATES:
        atoms = tables[code]
        q = {k: v for k, v in atoms.items() if not k.startswith("H")}
        for atom, value in atoms.items():
            if atom.startswith("H"):
                q[hydrogen_parent(atom, q)] += value
        if code in ("ASH", "GLH"):
            # No preference for an arbitrary carboxylate oxygen label.
            a, b = SITE["ASP" if code == "ASH" else "GLU"]
            q[a] = q[b] = (q[a] + q[b]) / 2
        goal = dict(FORMAL, HIP=1, CYM=-1).get(code, 0)
        if not q or abs(sum(q.values()) - goal) > 0.002:
            raise ValueError("Bad charge conservation for " + code)
        collapsed[code] = q
    d, e = collapsed["HID"], collapsed["HIE"]
    collapsed["HIS"] = {k: (d[k] + e[k]) / 2 for k in d}
    return collapsed


def alternate(code, pka, ph=PH):
    """Probability of a state other than the conventional charge at neutral pH."""
    if code not in SITE or not np.isfinite([pka, ph]).all():
        raise ValueError("Invalid ionization estimate")
    bound = 1 / (1 + 10.0 ** np.clip(ph - pka, -25, 25))
    return float(bound if code in ("ASP", "GLU", "HIS") else 1 - bound)


def electrostatics(atoms, state, table_path, *, ph=PH):
    """Formal, fixed partial and titration-weighted partial charges in e.

    For incomplete residues distribute no fictional charge over absent atoms.
    Simply omit their partial charge terms if nonterminal atoms are missing.
    Keep formal contacts for observed ionic centers. Do not invent chain-end
    charges at crystallographic gaps. The separately modeled OXT is omitted.
    """
    table = templates(table_path)
    definitions = residues(atoms)
    pos = {k: i for i, k in enumerate(definitions)}
    codes = list(definitions.values())
    groups = [{} for _ in codes]
    for i, (k, c, n, _, _) in enumerate(atoms):
        groups[pos[k]][n] = i
    disulfide = set()
    sulfur = [
        (i, atoms[g["SG"]][-1])
        for i, g in enumerate(groups)
        if codes[i] == "CYS" and "SG" in g
    ]
    if sulfur:
        from scipy.spatial import cKDTree

        for first, second in cKDTree([x for _, x in sulfur]).query_pairs(2.35):
            disulfide.update((sulfur[first][0], sulfur[second][0]))
    probs = np.zeros(len(codes))
    coupled = 0
    for i, code, pka, is_coupled in state.get("pka", []):
        if codes[i] != code or code not in SITE:
            raise ValueError("Mismatched titration identity")
        if is_coupled:
            coupled += 1
        elif i not in disulfide:
            probs[i] = alternate(code, pka, ph)
    array = np.zeros((len(atoms), 3), float)
    incomplete = 0
    for i, (code, g) in enumerate(zip(codes, groups, strict=True)):
        centers = SITE.get(code, ())
        if code in FORMAL:
            for name in centers:
                if name in g:
                    array[g[name], 0] = FORMAL[code] / len(centers)
        normal = table["CYX" if i in disulfide else code]
        if not normal.keys() <= g.keys():
            incomplete += 1
            for j in g.values():
                array[j, 1:] = array[j, 0]
            continue
        other = table.get(ALT.get(code))
        for n, x in normal.items():
            # AMBER99 has no deprotonated Tyr or neutral Arg here.
            # Localize the -1 change on their observed ionizable group.
            y = (
                other[n]
                if other
                else (
                    x - 1 / len(centers)
                    if n in centers and code in ("TYR", "ARG")
                    else x
                )
            )
            array[g[n], 1] = x
            array[g[n], 2] = x + probs[i] * (y - x)
    summary = dict(
        titratable=len(state.get("pka", [])),
        coupled=coupled,
        disulfide_cys=len(disulfide),
        incomplete=incomplete,
        uncertain=int(((probs > 0.10) & (probs < 0.90)).sum()),
        alternate=int((probs > 0.5).sum()),
        net=array.sum(axis=0).round(5).tolist(),
    )
    return array, probs, summary
