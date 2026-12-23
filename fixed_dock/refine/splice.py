"""Splice grows matching fragments from element and connectivity data."""
import heapq

import numpy as np
from scipy.spatial.distance import cdist


def mappings(graph, site):
    """Build native search guides from a separate pocket-defining molecule."""
    atoms = list(graph.GetAtoms())
    z = np.array([a.GetAtomicNum() for a in atoms])
    if min(len(z), len(site.points)) < 6:
        return []
    edges = np.zeros((len(z), len(z)))
    for bond in graph.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges[i, j] = edges[j, i] = 1
    d = cdist(site.points, site.points)
    other = ((d > .9) & (d < 1.95)).astype(float)
    compatible = z[:, None] == site.elements
    deg = edges.sum(1)[:, None] + other.sum(1)
    weight = compatible.astype(float)
    for _ in range(4):
        weight = compatible * (.2 + .8 * (edges @ weight @ other) * 2 / np.maximum(deg, 1))
        weight /= max(1., weight.max())
    neighbors = [[list(np.flatnonzero(row)) for row in m] for m in (edges, other)]
    candidates = {}
    for seed in np.argsort(-weight.ravel(), kind="stable")[:32]:
        u, v = np.unravel_index(seed, weight.shape)
        queue = [(-weight[u, v], u, v)]
        pairs, used = {}, set()
        while queue:
            neg, i, j = heapq.heappop(queue)
            if neg >= 0 or i in pairs or j in used:
                continue
            if any(edges[i, p] != other[j, q] for p, q in pairs.items()):
                continue
            pairs[i] = j
            used.add(j)
            for a in neighbors[0][i]:
                for b in neighbors[1][j]:
                    if a not in pairs and b not in used and compatible[a, b]:
                        heapq.heappush(queue, (-weight[a, b], a, b))
        if len(pairs) >= 6:
            match = tuple(sorted(pairs.items()))
            candidates[match] = sum(1 + weight[i, j] for i, j in match)
    guides = []
    for match in sorted(candidates, key=candidates.get, reverse=True):
        if any(len(set(match) & set(m)) >= .75 * len(match) for m in guides):
            continue
        guides.append(match)
        if len(guides) == 3:
            break
    return [(8, [(atoms[i].GetProp("ccd_name"), tuple(site.points[j])) for i, j in match])
            for match in guides]
