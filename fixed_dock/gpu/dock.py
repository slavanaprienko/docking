"""Experimental molecular docking with flexible search and Contest ranking."""

from dataclasses import dataclass
import numpy as np
from .ranking import features, tournament, diverse
from .portfolio import merge
from .search import search
from .relax import relax


@dataclass(frozen=True)
class Docked:
    """Arrays in preselection order, indices in final predicted order."""

    poses: np.ndarray
    energy: np.ndarray
    scores: np.ndarray
    order: np.ndarray


def dock(
    mol,
    encoded,
    ccd,
    center,
    ranker,
    *,
    device="cuda",
    starts=2048,
    steps=60,
    radius=10.0,
    seed=17,
    keep=24,
    prior=0.5,
    shapes=None,
    broad=False,
    coverage=False,
    workers=1,
    repair=False,
    cache=None,
    shell_weights=None,
    cuda_graph=False,
):
    """Generate poses and rank without a reference.

    Optional repair moves coordinates after ranking. Energies and scores
    refer to the pre-repair poses. Workers parallelize broad CPU features.
    Coverage combines grid and broad shortlists and returns at most nine
    poses, with marginal coverage gains in place of network scores.
    """
    energy, xyz = search(
        mol,
        encoded,
        center,
        device=device,
        starts=starts,
        steps=steps,
        radius=radius,
        seed=seed,
        keep=keep,
        shapes=shapes,
        cache=cache,
        shell_weights=shell_weights,
        capture=cuda_graph,
        direct=cuda_graph,
        return_all=broad or coverage,
    )
    poses = xyz.cpu().numpy().astype(float)
    if not len(poses):
        raise ValueError("Search produced no finite poses")
    energy = energy.cpu().numpy()
    if broad or coverage:
        indices = tournament(
            ranker, encoded, ccd, poses, keep=keep, seed=seed, workers=workers
        )
        if coverage:
            grid = diverse(poses, range(len(poses)), keep)

            def shortlist(ids):
                s = ranker.scores(features(encoded, ccd, poses[ids]), prior=prior)
                return ids[np.argsort(-s, kind="stable")[:9]]

            chosen, gains = merge(
                poses, shortlist(indices), shortlist(grid), return_gains=True
            )
            chosen = chosen[: min(keep, 9)]
            selected = poses[chosen]
            if repair:
                selected = relax(mol, encoded, selected, device=device)
            return Docked(
                selected, energy[chosen], gains[: len(chosen)], np.arange(len(chosen))
            )
        poses = poses[indices]
        energy = energy[indices]
    row = features(encoded, ccd, poses)
    scores = ranker.scores(row, prior=prior)
    if repair:
        poses = relax(mol, encoded, poses, device=device)
    return Docked(poses, energy, scores, np.argsort(-scores, kind="stable"))
