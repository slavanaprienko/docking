"""Archipelago combines independent searches with one physical scoring equation.

Each search draws a fresh set of starting conformers and optimizes them on
the same three grids. Give each search one unit of voting mass. A search
that generates many variants of a single minimum cannot drown out the rest.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .basins import Basins
from .model import CAP
from .rank import adjust, parameter_count, rule
from .spindrift import move

REPEATS = ("three", "adaptive")


@dataclass(frozen=True)
class Plan:
    rounds: int = 3
    agreement: float = 1.4
    support: float = 0.5

    def __post_init__(self):
        if (
            type(self.rounds) is not int
            or not 1 <= self.rounds <= 3
            or not np.isfinite(self.agreement)
            or self.agreement <= 0
            or not 0 < self.support <= 1
        ):
            raise ValueError("Invalid independent search plan")


def protocol(name):
    """Both runs pay for the same three constants and the stopping policy."""
    if name not in REPEATS:
        raise ValueError("Unknown Archipelago policy")
    return {**vars(Plan()), "adaptive": name == "adaptive"}


def validate_grid(name, budget, sampling, spacing, flexible, steps):
    if name and (budget, sampling, spacing, flexible, steps) != (
        "half",
        "mixed",
        0.60,
        True,
        2,
    ):
        raise ValueError(
            f"{name} needs the mixed half budget, 0.60 Å and two flexible steps"
        )


def count(energy, force, plan, *, cofactors=False, strain_guard=False):
    n = (
        parameter_count(
            energy,
            force=force,
            basin="mode",
            drift=True,
            current="unbiased",
            cofactors=cofactors,
            strain_guard=strain_guard,
        )
        + len(vars(plan))
        + 1
    )
    if n > CAP:
        raise ValueError("Repeat settings exceed the coefficient budget")
    return n


@dataclass(frozen=True)
class Island:
    initial: np.ndarray
    corrected: np.ndarray
    potential: np.ndarray
    mass: np.ndarray
    candidates: int
    ids: np.ndarray

    @classmethod
    def collect(cls, graph, *, ids, positions, corrected, values, policy, size):
        if (
            policy != rule("mode")
            or len(ids) != len(values)
            or positions.shape != corrected.shape
            or len(ids) > size
            or len(ids) > policy.limit
            or not np.issubdtype(np.asarray(ids).dtype, np.integer)
            or len(np.unique(ids)) != len(ids)
            or np.any(np.asarray(ids) < 0)
            or np.any(np.asarray(ids) >= size)
            or not np.isfinite(corrected).all()
        ):
            raise ValueError("Inconsistent independent search")
        population = Basins(positions, values, graph=graph, limit=policy.limit)
        if not np.array_equal(population.ids, np.arange(len(ids))):
            raise ValueError("Finalists must remain in score order")
        d2 = population.distance2
        copies = np.exp(-0.5 * d2 / policy.duplicate**2).sum(axis=0)
        scores = (values - values.max()) / policy.temperature
        log_mass = scores - policy.attenuation * np.log(copies)
        # A separate additive energy offset in each run is immaterial.
        offset = logsumexp(log_mass)
        return cls(
            positions,
            corrected,
            scores - offset,
            np.exp(log_mass - offset),
            size,
            np.asarray(ids),
        )


@dataclass(frozen=True)
class Election:
    initial: np.ndarray
    corrected: np.ndarray
    values: np.ndarray
    scores: np.ndarray
    support: np.ndarray
    distances: np.ndarray
    mass: np.ndarray

    @property
    def best(self):
        return int(np.argmax(self.scores))

    def first(self, graph):
        return move(graph, self.corrected, self.values, self.best)

    def confidence(self):
        """Mass supporting the winning neighborhood, not a hit probability."""
        return float(self.support[self.best])


def elect(graph, islands, *, recurrence=False):
    """Integrate the per-search vote densities in one receptor frame."""
    if not 1 <= len(islands) <= 3:
        raise ValueError("Expected one to three independent searches")
    policy = rule("mode")
    x = np.concatenate([a.initial for a in islands])
    corrected = np.concatenate([a.corrected for a in islands])
    logits = np.concatenate([a.potential for a in islands])
    # Preserve each search's candidate order during pairwise comparison.
    bank = Basins(x, -np.arange(len(x)), graph=graph, limit=len(x))
    k = np.exp(-0.5 * bank.distance2 / policy.width**2)
    votes = []
    start = 0
    for a in islands:
        stop = start + len(a.mass)
        votes.append(k[:, start:stop] @ a.mass)
        start = stop
    support = np.mean(votes, axis=0)
    if recurrence:
        # Average the square roots before squaring. A mode found by several
        # searches gets more weight than a peak confined to just one.
        support = np.square(np.mean(np.sqrt(votes), axis=0))
    scores = (1 - policy.fraction) * logits + policy.fraction * np.log(
        np.maximum(support, 1.0e-100)
    )
    mass = np.concatenate([island.mass for island in islands]) / len(islands)
    return Election(
        x, corrected, policy.temperature * logits, scores, support, bank.distance2, mass
    )


def recover(case, energy, force, seed, *, trace=None, coverage=None):
    """Save exactly the candidates that contribute to one three-grid vote."""
    if coverage == "weir":
        from .weir import pools

        pool = pools(case, energy, seed)[1]
    else:
        pool = case.search(
            sampling="mixed",
            spacing=0.60,
            budget="half",
            seed=seed,
            current="unbiased",
            force=force,
        )
    candidates = {}
    poses, ids, _, _ = adjust(
        case,
        pool,
        energy,
        force,
        modes=1,
        basin="mode",
        steps=2,
        flexible=True,
        drift=True,
        population=candidates,
        trace=trace,
        coverage=coverage,
    )
    result = Island.collect(case.graph, size=len(poses), **candidates)
    return result, poses[ids[0]], pool["poses_A"]


def seeds(seed, plan):
    """Keep the first seed fixed and derive each further one independently."""
    if not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("Invalid initial seed")
    generator = np.random.Generator(np.random.PCG64(seed))
    return (seed,) + tuple(
        int(i)
        for i in generator.integers(0, 2**63, size=plan.rounds - 1, dtype=np.uint64)
    )


def stop(graph, winners, election, plan):
    """Check agreement with the previous independent winner, before mixing."""
    if len(winners) >= plan.rounds or election.confidence() >= plan.support:
        return True
    if len(winners) < 2:
        return False
    pair = Basins(np.stack(winners[-2:]), [0.0, 0.0], graph=graph, limit=2)
    return bool(pair.distance2[0, 1] <= plan.agreement**2)


def predict(case, energy, force, *, seed, modes, repeats, logbook=None, coverage=None):
    """Pool votes from independent conformer searches, preserving raw indices."""
    from .engine import diverse

    schedule = protocol(repeats)
    plan = Plan()
    islands, winners, keep, records = [], [], [], []
    trace = [] if logbook is not None else None
    size = 0
    for value in seeds(seed, plan):
        island, best, _ = recover(
            case, energy, force, value, trace=trace, coverage=coverage
        )
        keep.append(size + island.ids)
        size += island.candidates
        islands.append(island)
        winners.append(best)
        decision = elect(case.graph, islands)
        records.append(
            {
                "seed": value,
                "candidates": island.candidates,
                "voters": len(island.ids),
                "support": decision.confidence(),
            }
        )
        if schedule["adaptive"] and stop(case.graph, winners, decision, plan):
            break
    kept = np.concatenate(keep)
    if coverage:
        from .weir import cover

        distances = decision.distances
        kernel = np.exp(-0.5 * distances / rule("mode").width ** 2)
        ids = cover(distances, kernel, decision.mass, decision.best, modes)
    else:
        ids = diverse(decision.initial, decision.scores, modes)
    x = decision.corrected.copy()
    for i in ids:
        x[i] = move(case.graph, decision.corrected, decision.values, i)
    if logbook is not None:
        from .basis import Terms
        from .logbook import explain

        if any(t[0] != trace[0][0] for t in trace):
            raise ValueError("Scoring terms changed across searches")
        measurements = Terms(trace[0][0], np.concatenate([t[1] for t in trace]))
        raw = np.concatenate([t[2] for t in trace])
        logbook.update(
            explain(
                energy,
                measurements,
                kept,
                ids,
                raw,
                decision.scores,
                policy=rule("mode"),
            )
        )
        logbook.update(
            normalization="Vote includes normalization to unit mass per search",
            rounds=records,
        )
    return x, ids, decision.scores, kept, size, records
