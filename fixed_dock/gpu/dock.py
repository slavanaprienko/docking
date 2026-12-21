"""Experimental molecular docking with flexible search and Contest ranking."""

from dataclasses import dataclass
import numpy as np
from .ranking import features, tournament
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
    seed=17,
    keep=24,
    prior=0.5,
    shapes=None,
    broad=False,
    workers=1,
    repair=False,
    cache=None,
    cuda_graph=False,
):
    """Generate poses and rank without a reference.

    Optional repair moves coordinates after ranking. Energies and scores
    refer to the pre-repair poses. Workers parallelize broad CPU features.
    """
    energy, xyz = search(
        mol,
        encoded,
        center,
        device=device,
        starts=starts,
        steps=steps,
        seed=seed,
        keep=keep,
        shapes=shapes,
        cache=cache,
        capture=cuda_graph,
        direct=cuda_graph,
        return_all=broad,
    )
    poses = xyz.cpu().numpy().astype(float)
    if not len(poses):
        raise ValueError("Search produced no finite poses")
    energy = energy.cpu().numpy()
    if broad:
        indices = tournament(
            ranker, encoded, ccd, poses, keep=keep, seed=seed, workers=workers
        )
        poses = poses[indices]
        energy = energy[indices]
    row = features(encoded, ccd, poses)
    scores = ranker.scores(row, prior=prior)
    if repair:
        poses = relax(mol, encoded, poses, device=device)
    return Docked(poses, energy, scores, np.argsort(-scores, kind="stable"))
