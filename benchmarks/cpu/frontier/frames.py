"""Geometry of external training complexes. No docking or scoring dependencies."""

from collections import defaultdict
from functools import lru_cache

import gemmi
import numpy as np
from scipy.spatial.distance import cdist


@lru_cache(maxsize=80)
def ligand_info(corpus, key):
    with np.load(corpus / key / "coordinates.npz") as z:
        points = z["references_A"][int(z["primary_reference"])]
        elements = np.array([gemmi.Element(x).atomic_number for x in z["ccd_elements"]])
    return points, elements


@lru_cache(maxsize=80)
def pocket_chains(corpus, key):
    marker, _ = ligand_info(corpus, key)
    block = gemmi.cif.read_file(str(corpus / key / "receptor.cif")).sole_block()
    table = block.find(
        "_atom_site.",
        [
            "label_atom_id",
            "label_comp_id",
            "auth_asym_id",
            "auth_seq_id",
            "pdbx_PDB_ins_code",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
        ],
    )
    chains = defaultdict(dict)
    for atom, res, chain, seq, icode, x, y, z in table:
        if atom != "CA":
            continue
        xyz = np.array([float(x), float(y), float(z)])
        local = np.min(np.linalg.norm(marker - xyz, axis=1)) < 14
        chains[chain][seq, icode, res] = (xyz, local)
    return list(chains.values())


def fit(source, target):
    center1, center2 = source.mean(0), target.mean(0)
    u, _, v = np.linalg.svd((source - center1).T @ (target - center2))
    rot = u @ np.diag([1.0, 1.0, np.linalg.det(u @ v)]) @ v
    return rot, center2 - center1 @ rot


def matching_atoms(a, b, sequence=False):
    if not sequence:
        keys = sorted(a.keys() & b.keys())
        local = [k for k in keys if a[k][1] and b[k][1]]
        return [(b[k][0], a[k][0]) for k in local]
    aa, bb = list(a), list(b)

    def letters(keys):
        return "".join(gemmi.find_tabulated_residue(k[2]).one_letter_code.strip() or "X" for k in keys)

    sa, sb = letters(aa), letters(bb)
    if not sa or not sb:
        return []
    aligned = gemmi.align_string_sequences(list(sa), list(sb), [])
    g1, g2 = aligned.add_gaps(sa, 1), aligned.add_gaps(sb, 2)
    if len(g1) != len(g2):
        return []
    i = j = 0
    result = []
    for c, d in zip(g1, g2):
        if c != "-" and d != "-" and c == d and a[aa[i]][1] and b[bb[j]][1]:
            result.append((b[bb[j]][0], a[aa[i]][0]))
        i += c != "-"
        j += d != "-"
    return result


def aligned_marker(corpus, query, donor):
    qxyz, _ = ligand_info(corpus, query)
    dxyz, dz = ligand_info(corpus, donor)
    best = None
    for sequence in (False, True):
        for a in pocket_chains(corpus, query):
            for b in pocket_chains(corpus, donor):
                pairs = matching_atoms(a, b, sequence)
                if len(pairs) < 12:
                    continue
                source, target = np.asarray(pairs).transpose(1, 0, 2)
                keep = np.ones(len(pairs), bool)
                for _ in range(3):
                    if keep.sum() < 12:
                        break
                    r, t = fit(source[keep], target[keep])
                    errors = np.linalg.norm(source @ r + t - target, axis=1)
                    keep = errors < 2.0
                if keep.sum() < 12:
                    continue
                rmse = np.sqrt(np.mean(errors[keep] ** 2))
                if rmse > 1.5:
                    continue
                marker = dxyz @ r + t
                # Both ligands must occupy the same training pocket. This is a
                # training-pair selection step using external crystal structures.
                distance = cdist(qxyz, marker)
                overlap = 0.5 * ((distance.min(0) < 3).mean() + (distance.min(1) < 3).mean())
                if overlap < 0.30:
                    continue
                score = keep.sum() * overlap / (1 + rmse)
                if best is None or score > best[0]:
                    best = score, marker, dz
        if best is not None:
            break
    return None if best is None else (best[1], best[2])
