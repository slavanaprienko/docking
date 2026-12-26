"""Backstay evaluates the same contact potential before and after physical motion.

Keep the evidence from the search fixed. Let contacts and ligand geometry
change. One coefficient vector selects the candidates and scores the mean
contact geometry along a bounded, physically realizable displacement.
"""

from dataclasses import dataclass

import numpy as np

from . import capstan, clasp, seiche
from .basins import Basins
from .basis import Terms
from .rank import expanded, parameter_count, rule
from .spindrift import move


@dataclass(frozen=True)
class Trajectory:
    ids: np.ndarray
    original: np.ndarray
    corrected: np.ndarray
    start: Terms
    finish: Terms
    penalty: np.ndarray | None = None

    def blend(self, fraction):
        if not 0 <= fraction <= 1:
            raise ValueError("Contact fraction outside the path")
        if fraction == 0:
            return self.start
        if fraction == 1:
            return self.finish
        return Terms(
            self.start.names,
            (1 - fraction) * self.start.matrix + fraction * self.finish.matrix,
        )

    def measurements(self, graph, energy, fraction, policy):
        terms = self.blend(fraction)
        response = seiche.active(energy)
        if response is None:
            return terms
        kernel = None
        if response != "surge":
            # Preserve nomination order when measuring the geometry kernel.
            n = len(self.original)
            bank = Basins(self.original, -np.arange(n), graph=graph, limit=n)
            d2 = bank.distance2.astype(np.float32).astype(float)
            kernel = np.exp(-0.5 * d2 / policy.width**2)
        change = seiche.measure(
            response, self.start.names, self.start.matrix, self.finish.matrix, kernel
        )
        return seiche.append(terms, response, change)

    def choose(self, graph, energy, *, fraction, basin, drift, modes=1, logbook=None):
        from .engine import diverse

        policy = rule(basin)
        terms = self.measurements(graph, energy, fraction, policy)
        values = energy(terms)
        if self.penalty is not None:
            values -= self.penalty
        # Positions in the original search define the population. Overlapping
        # solutions remain different if their final forces happened to coincide.
        bank = Basins(self.original, values, graph=graph, limit=policy.limit)
        scores = bank.free_energy(policy)
        selected = diverse(self.original, scores, modes)
        if logbook is not None:
            from .logbook import explain

            logbook.update(
                explain(
                    energy,
                    terms,
                    self.ids,
                    selected,
                    values,
                    scores,
                    policy=policy,
                    fraction=fraction,
                )
            )
        x = self.corrected.copy()
        if drift:
            for i in selected:
                x[i] = move(graph, self.corrected, values, i)
        return x, selected, scores, self.ids


def path(case, pool, energy, force, *, limit, terms=None, scores=None):
    """Nominate candidates before recomputing any geometry. No pose labels."""
    if (
        energy.family != "full"
        or not energy.use_box
        or force is None
        or not 1 <= limit <= 128
    ):
        raise ValueError("Backstay needs a complete potential and contact forces")
    if terms is None:
        terms = expanded(case.features(pool, energy), energy, case.graph, pool)
    if scores is None:
        scores = capstan.select(terms, energy)
    obstacles = getattr(case, "obstacles", None)
    if obstacles is not None:
        scores = scores - obstacles.penalty(case.graph, pool["poses_A"])
    if len(scores) != len(terms.matrix) or len(scores) != len(pool["poses_A"]):
        raise ValueError("Wrong number of candidate scores")
    ids = np.argsort(-scores, kind="stable")[:limit]
    x = pool["poses_A"][ids]
    y = case.correct(x, np.arange(len(ids)), force, steps=2, flexible=True)
    current = dict(
        poses_A=y, ccd_names=pool["ccd_names"], native_energy=pool["native_energy"][ids]
    )
    updated = case.features(current, energy)
    # The strain terms depend on the actual torsion angles. A flexible
    # update can change them, even with a fixed receptor and bond graph.
    if any(k.startswith(("self.", "torsion.")) for k in energy.weights):
        updated = expanded(updated, energy, case.graph, current)
    if terms.names[: len(updated.names)] != updated.names or any(
        not name.startswith("wake.") for name in terms.names[len(updated.names) :]
    ):
        raise ValueError("Unexpected physical terms")
    original = Terms(terms.names, terms.matrix[ids])
    matrix = original.matrix.copy()
    refresh = [
        i for i, name in enumerate(updated.names) if not name.startswith("native.")
    ]
    matrix[:, refresh] = updated.matrix[:, refresh]
    final = Terms(terms.names, matrix)
    if capstan.active(energy):
        torsions = capstan.articulated(energy)
        field = capstan.measure(case, y, articulated=torsions)
        omit = capstan.no_wake(energy)
        original = capstan.attach(original, field, articulated=torsions, no_wake=omit)
        final = capstan.attach(final, field, articulated=torsions, no_wake=omit)
        if clasp.active(energy):
            # Bond competition is a property of the initial search minimum.
            latch = clasp.independent(energy)
            occupancy = clasp.measure(case, x, latch=latch)
            cinch = clasp.compressed(energy)
            original = clasp.attach(original, occupancy, latch=latch, cinch=cinch)
            final = clasp.attach(final, occupancy, latch=latch, cinch=cinch)
    penalty = obstacles.penalty(case.graph, y) if obstacles is not None else None
    return Trajectory(ids, x, y, original, final, penalty)


def predict(case, pool, energy, force, *, modes, basin, drift, fraction, logbook=None):
    count = parameter_count(
        energy,
        force=force,
        basin=basin,
        drift=drift,
        cofactors=getattr(case, "obstacles", None) is not None,
    )
    if count + 1 >= 1000:
        raise ValueError("No room for the contact fraction in the parameter budget")
    current = path(case, pool, energy, force, limit=rule(basin).limit)
    return current.choose(
        case.graph,
        energy,
        fraction=fraction,
        basin=basin,
        drift=drift,
        modes=modes,
        logbook=logbook,
    )
