"""Score the 24 diverse native placements before the final nine-pose shortlist."""

import numpy as np

from . import sextant, shoal
from .context import atom_features


def site_context(xyz, raw_features, teacher, order):
    """Keep the full candidate neighborhood context for the selected poses."""
    candidates, features = shoal.candidate_features(xyz, raw_features, teacher, order)
    return features[np.searchsorted(candidates, order)]


def box_context(raw_features, order):
    # Quay's first 16 features describe template geometry, ending in energy
    # per heavy atom. The following features are aggregate physical terms.
    # This reproduces the marker-free shortlist features at zero displacement.
    chemical = raw_features[order, 15:16 + len(sextant._terms())]
    relative = (chemical - chemical.mean(0)) / np.maximum(chemical.std(0), .06)
    return np.ascontiguousarray(np.column_stack((chemical, np.clip(relative, -6, 6),
                                                  np.log1p(np.arange(len(order))),
                                                  raw_features[order, -8], np.zeros(len(order)))), dtype=np.float32)


def choose(model, receptor, ligand, names, xyz, raw_features, teacher, order, native, *, chain=None, portable=False):
    atom, edges = atom_features(receptor, ligand, names, xyz[order], native=native, chain=chain)
    context = site_context(xyz, raw_features, teacher, order)
    if portable:
        from .tiller import ballast_scores as scores
    else:
        from .ballast import scores
    values, penalty, threshold = scores(model, atom, edges, context, site=True)
    adjusted = values - penalty * np.log1p(np.arange(len(values)))
    best = int(np.argmax(adjusted))
    return int(order[best if adjusted[best] - adjusted[0] >= threshold else 0])
