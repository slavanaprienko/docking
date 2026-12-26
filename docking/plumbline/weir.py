"""Weir keeps distinct local minima in the vote. Compass Rose widens the output.

Both reuse the distances and length scales in the existing voting rule. The
first operation changes who votes. The second preserves the winning pose and
chooses alternatives for the remaining portion of the vote distribution.
"""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from .basins import Basins
from .engine import BINARY, combine_pools, diverse
from .spindrift import move
from .undertow import CURRENTS

VARIANTS = ("rose", "weir")
SEPARATION = 1.0


def protocol(name):
    """Count the selector and each additional control, including fixed angles."""
    if name not in VARIANTS:
        raise ValueError("Unknown coverage rule")
    settings = {"rose": True, "separation_A": SEPARATION}
    if name == "weir":
        from . import marlinspike as ms

        settings.update(
            defer=True,
            gimbal=True,
            graft=True,
            limit=ms.LIMIT,
            donors=ms.PARENTS,
            parents=ms.BATCH,
            branches=len(ms.OFFSETS),
            separation_branch_A=ms.BRANCH_SEPARATION,
            refinement_seed=ms.REFINEMENT_SEED,
            **{f"rotation_{i}": v for i, v in enumerate(ms.OFFSETS)},
        )
    return settings


def pools(case, energy, seed):
    """Add torsion scans and grafts to a three-grid search of the same query."""
    from docking.refine import kestrel
    from .marlinspike import propose, refine
    from .rank import evaluate

    base = case.search(sampling="mixed", spacing=0.60, budget="half", seed=seed)
    values = evaluate(
        case.features(base, energy), energy, case.graph, base, basin="mode"
    )
    current = CURRENTS["unbiased"]
    with TemporaryDirectory() as d:
        path = Path(d) / "shapes.cif"
        kestrel.append(case.ligand, path, seed=(seed + 14) % (1 << 64))
        three = combine_pools(
            base,
            case._search(
                path,
                "half",
                (seed + current.seed_offset) % (1 << 64),
                BINARY,
                contacts=True,
                spacing=current.spacing,
            ),
        )
        combined = three
        for name in ("gimbal", "marlinspike"):
            attempts = propose(case.graph, base["poses_A"], values, name)
            if len(attempts):
                extra = refine(case, path, attempts, spacing=current.spacing)
                if len(extra["poses_A"]):
                    combined = combine_pools(combined, extra)
    return three, combined


def thin(graph, xyz, values, policy):
    """Visit in score order, deferring symmetry-equivalent duplicates.

    The tree uses coordinates in the pocket frame. A graph automorphism can
    exchange chemically equivalent atoms, but cannot translate the molecule.
    Restore the best deferred poses when fewer than 128 minima are available.
    """
    x = np.asarray(xyz, dtype=float)
    scores = np.asarray(values, dtype=float)
    if (
        x.shape != (len(scores), graph.GetNumAtoms(), 3)
        or scores.shape != (len(x),)
        or not len(x)
        or not np.isfinite(scores).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected one score per ordered ligand conformation")
    order = np.argsort(-scores, kind="stable")
    if len(x) <= policy.limit:
        return order
    tree = cKDTree(x.reshape(len(x), -1))
    maps = np.asarray(
        graph.GetSubstructMatches(
            graph, uniquify=False, useChirality=True, maxMatches=64
        ),
        dtype=int,
    )
    if maps.ndim != 2 or maps.shape[1] != x.shape[1]:
        raise ValueError("Missing ligand symmetry mapping")
    radius = policy.duplicate * np.sqrt(x.shape[1])
    blocked = np.zeros(len(x), dtype=bool)
    selected = np.zeros(len(x), dtype=bool)
    count = 0
    for i in order:
        if blocked[i]:
            continue
        selected[i] = True
        count += 1
        if count == policy.limit:
            break
        variants = x[i, maps].reshape(len(maps), -1)
        for near in tree.query_ball_point(variants, radius):
            blocked[near] = True
    if count < policy.limit:
        selected[order[~selected[order]][: policy.limit - count]] = True
    return order[selected[order]]


def rose(bank, policy, first, count=9):
    """Greedily maximize additional covered vote mass, preserving first place.

    Each voter contributes its strongest overlap with any pose selected so far.
    Choosing another pose in the same neighborhood gets credit only for an
    increase in overlap. All measurements precede force correction.
    """
    if (
        type(count) is not int
        or not 1 <= count <= 9
        or not 0 <= first < len(bank.ids)
        or len(bank.ids) > policy.limit
    ):
        raise ValueError("Invalid output count or first nominee")
    d2 = bank.distance2
    kernel = np.exp(-0.5 * d2 / policy.width**2)
    copies = np.exp(-0.5 * d2 / policy.duplicate**2).sum(axis=0)
    s = bank.scores[bank.ids]
    mass = np.exp((s - s.max()) / policy.temperature) / copies**policy.attenuation
    return cover(d2, kernel, mass, first, count)


def cover(d2, kernel, mass, first, count):
    """The mass vector can also be an equally weighted mixture of searches."""
    n = len(mass)
    if (
        d2.shape != (n, n)
        or kernel.shape != d2.shape
        or not 0 <= first < n
        or type(count) is not int
        or not 1 <= count <= 9
        or not np.all(np.isfinite(mass))
        or np.any(mass < 0)
        or mass.sum() <= 0
    ):
        raise ValueError("Invalid coverage request")
    chosen = [int(first)]
    covered = kernel[first].copy()
    while len(chosen) < count:
        gain = np.maximum(0.0, kernel - covered) @ mass
        gain[np.min(d2[chosen], axis=0) < SEPARATION**2] = -np.inf
        j = int(np.argmax(gain))
        if not np.isfinite(gain[j]):
            break
        chosen.append(j)
        np.maximum(covered, kernel[j], out=covered)
    return chosen


@dataclass
class Ballot:
    ids: np.ndarray
    ordinary: list[int]
    compass: list[int]
    levels: np.ndarray

    @classmethod
    def choose(cls, graph, xyz, values, policy, *, spread):
        """Keep the original ordering outside the 128 candidates used for voting."""
        order = np.argsort(-values, kind="stable")
        ids = thin(graph, xyz, values, policy) if spread else order[: policy.limit]
        bank = Basins(xyz[ids], values[ids], limit=policy.limit, graph=graph)
        if not np.array_equal(bank.ids, np.arange(len(ids))):
            raise ValueError("Candidate order changed")
        levels = bank.free_energy(policy)
        # If fewer than nine distinct outputs survive, fill from the rest of
        # the search in the original score order. Each voter precedes all of
        # these fallback poses, including in a tie at the boundary.
        tail = order[~np.isin(order, ids)]
        sequence = np.r_[ids[np.argsort(-levels, kind="stable")], tail]
        ordinary = [
            int(sequence[i]) for i in diverse(xyz[sequence], -np.arange(len(xyz)), 9)
        ]
        first = int(np.argmax(levels))
        compass = [int(ids[i]) for i in rose(bank, policy, first)]
        if len(compass) < 9:
            # Test each fallback against all chosen poses under graph symmetry.
            matches = graph.GetSubstructMatches(
                graph, uniquify=False, useChirality=True, maxMatches=64
            )
            for idx in tail:
                alternative = xyz[idx, np.asarray(matches)]
                d = xyz[compass, None] - alternative[None]
                if np.min(np.square(d).sum(3).mean(2)) >= SEPARATION**2:
                    compass.append(int(idx))
                    if len(compass) == 9:
                        break
        if ordinary[0] != compass[0]:
            raise AssertionError("Alternatives displaced the winning nominee")
        return cls(ids, ordinary, compass, levels)

    def output(self, graph, corrected, values):
        positions = {idx: j for j, idx in enumerate(self.ids)}
        chosen = set(self.ordinary) | set(self.compass)
        voters, support = corrected[self.ids], values[self.ids]
        poses = {
            i: move(graph, voters, support, positions[i])
            if i in positions
            else corrected[i]
            for i in chosen
        }
        return tuple(
            np.stack([poses[i] for i in order])
            for order in (self.ordinary, self.compass)
        )
