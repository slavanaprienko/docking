"""Native archive selection with an optional Rosette pose adjustment."""
import numpy as np

from .prediction import Refined, candidates, cover, validate
from .rigid._native import library


def select(pool, graph, native, prior, modes):
    """Rerank from site geometry without computing a second receptor model."""
    xyz, energy, evidence, preference, _, _, ranked = validate(pool)
    order = ranked
    count = 0
    fallback = None
    if prior is not None:
        if len(xyz) >= 24:
            ids = candidates(evidence, preference)
            elements = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
            bias = prior.adjustment(xyz[ids], elements)
            mass = (evidence[ids] + bias)[None]
            scores = (preference[ids] + bias)[None]
            order = ids[cover(library(native), xyz[ids], mass, scores)[0]]
            count = len(ids)
        else:
            fallback = "fewer_than_24_modes"
    chosen = order[:modes].astype(np.intp)
    points = xyz[chosen].astype(float)
    info = dict(fallback=fallback, pool_size=len(xyz), original_order=ranked.tolist(),
                order=order.tolist(), selected=chosen.tolist(), rescored_candidates=count,
                displacement_A=[0.] * len(chosen))
    return Refined(chosen, points, points.copy(), energy[chosen], info)
