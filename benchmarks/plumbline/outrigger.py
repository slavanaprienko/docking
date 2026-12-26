"""Test spatial voting rules on exactly the same finalists and force updates."""

import numpy as np

from docking.plumbline.basins import Basins
from docking.plumbline.outrigger import consensus, overlap, sphere
from docking.plumbline.spindrift import move

METHODS = (
    "mode",
    "endpoint",
    "outrigger",
    "sphere",
    "squall",
    "crosswind",
    "starboard",
    "robust",
)


def proposals(graph, split, *, ids, positions, corrected, values, policy):
    """Compare independent proposals before reading validation coordinates."""
    if len(set(ids)) != len(ids) or split <= 0:
        raise ValueError("Invalid initial search")
    original = Basins(positions, values, limit=policy.limit, graph=graph)
    end = Basins(corrected, values, limit=policy.limit, graph=graph)
    if not np.array_equal(original.ids, np.arange(len(ids))):
        raise ValueError("Expected finalists in score order")
    d2 = original.distance2
    final = end.distance2
    k = np.exp(-0.5 * d2 / policy.width**2)
    k_end = np.exp(-0.5 * final / policy.width**2)
    partial = overlap(graph, positions, policy.width)
    separate = np.asarray(ids) >= split
    # Hold the pre-correction duplicate penalty fixed except for 'endpoint',
    # which models the population after moving every candidate.
    decision = {
        "mode": consensus(values, d2, k, policy),
        "endpoint": consensus(values, final, k_end, policy),
        "outrigger": consensus(values, d2, partial, policy),
        "sphere": consensus(values, d2, sphere(d2, policy.width), policy),
        "squall": consensus(values, d2, sphere(final, policy.width), policy),
        "crosswind": consensus(values, d2, k, policy, separate),
        "starboard": consensus(values, d2, partial, policy, separate),
    }
    out = {}
    moved = {}
    for name, scores in decision.items():
        index = int(np.argmax(scores))
        if index not in moved:
            moved[index] = move(graph, corrected, values, index)[None]
        out[name] = moved[index]
    chosen = int(np.argmax(decision["mode"]))
    out["robust"] = move(graph, corrected, values, chosen, robust=True)[None]
    return out
