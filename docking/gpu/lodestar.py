"""Lodestar reranks Mooring poses using the site molecule's shared scaffold."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds, rdFMCS


def match_scores(probe, site, poses):
    # The site SDF contains elements and positions, without a bond table.
    ref = Chem.Mol(site)
    rdDetermineBonds.DetermineConnectivity(ref)
    ref.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(ref)
    common = rdFMCS.FindMCS(
        [probe, ref],
        timeout=2,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        bondCompare=rdFMCS.BondCompare.CompareAny,
    )
    coverage = 2 * common.numAtoms / (probe.GetNumAtoms() + ref.GetNumAtoms())
    empty = np.zeros(len(poses))
    if common.canceled or common.numAtoms < 8 or coverage < 0.35:
        return empty, 0
    pattern = Chem.MolFromSmarts(common.smartsString)
    left = probe.GetSubstructMatches(pattern, uniquify=False, maxMatches=33)
    right = ref.GetSubstructMatches(pattern, uniquify=False, maxMatches=33)
    if not left or not right or max(len(left), len(right)) > 32:
        return empty, 0
    xyz = ref.GetConformer().GetPositions()
    target = xyz[np.array(right)]
    score = empty
    for idx in left:
        delta = poses[:, None, idx, :] - target[None, :, :, :]
        quality = np.exp(-np.square(delta).sum(-1) / (2 * 1.5**2)).mean(-1)
        score = np.maximum(score, quality.max(1))
    return score, coverage


def rerank(mol, poses, scores, points, elements):
    """Infer site connectivity from heavy atoms exactly as in the panel."""
    if len(points) != len(elements):
        raise ValueError("Site coordinates and elements disagree")
    site = Chem.RWMol()
    conf = Chem.Conformer(len(points))
    for i, (xyz, element) in enumerate(zip(points, elements)):
        site.AddAtom(Chem.Atom(int(element)))
        conf.SetAtomPosition(i, xyz.tolist())
    site.AddConformer(conf)
    matches, coverage = match_scores(mol, site.GetMol(), poses)
    return scores + 4 * coverage * (matches - matches.mean())
