"""Telltale estimates the support for a binding mode under one fixed energy.

Only the first score ranks the complete search pool. A second linear equation
compares the 128 most favorable poses, using the same energy to weight local
populations. A protein's identity and the training set are never consulted.
"""

import numpy as np
from scipy.spatial.distance import cdist

from .basins import Basins
from .basis import Terms
from .model import CAP

LIMIT = 128
TEMPERATURES = (0.7, 1.4)
RADII = (1.0, 1.6, 2.5)
DUPLICATE = 0.6
SETTINGS = (LIMIT, *TEMPERATURES, *RADII, DUPLICATE)


def _log(x):
    return np.log(np.maximum(x, 1.0e-10))


def _anchoring(terms, x, graph, weights):
    """Boltzmann agreement per atom. Retain partial support for flexible poses."""
    n, m, _ = x.shape
    groups = {
        "ring": np.array([a.IsInRing() for a in graph.GetAtoms()]),
        "polar": np.array([a.GetAtomicNum() in (7, 8, 16) for a in graph.GetAtoms()]),
        "terminal": np.array([a.GetDegree() == 1 for a in graph.GetAtoms()]),
    }
    votes = np.empty((n, m, 2))
    for i in range(m):
        d2 = cdist(x[:, i], x[:, i], "sqeuclidean")
        for k, radius in enumerate((RADII[0], RADII[-1])):
            votes[:, i, k] = np.exp(-0.5 * d2 / radius**2) @ weights
    for k, label in enumerate(("local", "broad")):
        mass = votes[:, :, k]
        key = f"population.atom.{label}"
        terms[key + ".mean"] = mass.mean(1)
        terms[key + ".log"] = _log(mass).mean(1)
        terms[key + ".min"] = mass.min(1)
        terms[key + ".max"] = mass.max(1)
        terms[key + ".sd"] = mass.std(1)
        for kind, selected in groups.items():
            terms[key + "." + kind] = mass[:, selected].sum(1) / max(1, selected.sum())


def observe(graph, xyz, scores):
    bank = Basins(xyz, scores, graph=graph, limit=LIMIT)
    ids, x = bank.ids, bank.xyz
    delta = bank.scores[ids] - bank.scores[ids[0]]
    d2 = bank.distance2
    centers = x.mean(1)
    translation2 = cdist(centers, centers, "sqeuclidean")
    rotation2 = np.maximum(0.0, d2 - translation2)
    repeated = np.exp(-0.5 * d2 / DUPLICATE**2).sum(1)
    other = ~np.eye(len(ids), dtype=bool)
    terms = {
        "population.energy": delta,
        "population.energy_relative": delta / max(0.5, delta.std()),
        "population.energy_mass": np.exp(delta),
        "population.repeats": _log(repeated),
    }
    for t, temp in enumerate(TEMPERATURES):
        tag = f"population.t{t}."
        population = np.exp(delta / temp) / np.sqrt(repeated)
        weights = population / population.sum()
        terms[tag + "mean_distance"] = np.sqrt(d2) @ weights
        terms[tag + "dispersion"] = np.log1p(d2 @ weights)
        for j, radius in enumerate(RADII):
            g = np.exp(-0.5 * d2 / radius**2)
            mass = g @ weights
            others = (g * other) @ weights
            key = tag + "pose" + str(j)
            terms[key + ".log"] = _log(mass)
            terms[key + ".mass"] = mass
            terms[key + ".neighbors"] = np.log1p(LIMIT * others)
            terms[key + ".share"] = np.divide(others, mass, out=np.zeros_like(mass), where=mass > 0)
            # A ligand can support one center and multiple orientations there.
            for label, distances in (("center", translation2), ("orientation", rotation2)):
                kernel = np.exp(-0.5 * distances / radius**2)
                terms[key + "." + label] = _log(kernel @ weights)
        if t == 0:
            _anchoring(terms, x, graph, weights)
    a = np.column_stack(list(terms.values())).astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Invalid binding-mode support")
    return ids, Terms(tuple(terms), a)


def validate(base, population):
    if (
        base.family != "full"
        or population.family != "full"
        or not population.use_box
        or not all(k.startswith("population.") for k in population.weights)
    ):
        raise ValueError("Expected a complete energy and a Telltale score")
    total = len(base.weights) + len(population.weights) + len(SETTINGS)
    if total > CAP:
        raise ValueError("Combined fitted scores exceed the budget")
    return total


def rank(graph, xyz, values, model):
    ids, terms = observe(graph, xyz, values)
    support = model(terms)
    out = np.array(values, dtype=float, copy=True)
    out[ids] = values[ids[-1]] + support - support.min()
    return out
