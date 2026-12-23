"""Molecular docking with flexible search and Contest ranking."""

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
    energy: np.ndarray | None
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
    placement_trials=1,
    vote=False,
    probe_starts=None,
    probe_steps=8,
    probe_policy="stratified",
):
    """Generate poses and rank without a reference.

    Optional repair moves coordinates after ranking. Energies and scores
    refer to the pre-repair poses. Workers parallelize broad CPU features.
    Coverage combines grid and broad shortlists and returns at most nine
    poses, with marginal coverage gains in place of network scores.
    Vote uses all trajectories and returns up to keep poses with marginal
    gains. Its distance matrix requires quadratic space in the start count.
    With probe_starts set, probe that many trajectories, then continue
    starts trajectories selected by neural score, energy and conformer group.
    The step budget includes the probe. The default skips this stage.
    """
    if vote and (broad or coverage or starts > 4096):
        raise ValueError(
            "Voting requires at most 4096 starts and no other selection policy"
        )
    if probe_policy not in ("stratified", "energy"):
        raise ValueError("Unknown probe policy")
    select_starts = None
    if probe_starts is not None:
        from .triage import selector

        groups = 2 * (len(shapes) if shapes is not None else 1)
        if (
            not isinstance(probe_starts, int)
            or not probe_starts >= starts >= groups
            or not 0 <= probe_steps < steps
        ):
            raise ValueError(
                "Invalid probe budget or too few survivors for conformer groups"
            )
        select_starts = selector(probe_policy, starts, ranker, encoded, ccd, groups)
    energy, xyz = search(
        mol,
        encoded,
        center,
        device=device,
        starts=probe_starts if select_starts is not None else starts,
        select_starts=select_starts,
        probe_steps=probe_steps if select_starts is not None else 0,
        steps=steps,
        radius=radius,
        seed=seed,
        keep=keep,
        shapes=shapes,
        cache=cache,
        shell_weights=shell_weights,
        capture=cuda_graph,
        direct=cuda_graph or vote,
        placement_trials=placement_trials,
        return_all=broad or coverage or vote,
    )
    poses = xyz.cpu().numpy().astype(float)
    if not len(poses):
        raise ValueError("Search produced no finite poses")
    energy = energy.cpu().numpy()
    if vote:
        from .vote import score_pool, select

        logits = score_pool(
            ranker, encoded, ccd, poses, seed=seed, workers=workers, prior=prior
        )
        ids, gains = select(poses, logits, keep=keep, device=device, return_gains=True)
        selected = poses[ids]
        if repair:
            selected = relax(mol, encoded, selected, device=device)
        return Docked(selected, energy[ids], gains, np.arange(len(ids)))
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
