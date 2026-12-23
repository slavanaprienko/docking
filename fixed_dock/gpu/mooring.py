"""Mooring docking at an independently supplied molecular site."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
import torch

from benchmarks.run import read_ccd
from fixed_dock.inputs import heavy_graph
from fixed_dock.site import _points
from fixed_dock.refine import physics
from fixed_dock.refine.rigid import _native
from .conformers import conformers
from .dock import Docked, dock
from .ranking import Ranker

STARTS = 1024
STEPS = 80
KEEP = 40
SHAPES = 16
SEED = 17
RADIUS = 10.0
PLACEMENT_TRIALS = 8


def overlap(poses, site, protein):
    """Weight local receptor contacts equally across occupied regions."""
    d = cdist(protein, site).min(1)
    p = protein[d < 10]
    target = d[d < 10]
    out = []
    for x in poses:
        distance = cdist(p, x).min(1)
        shape = cdist(x, site)

        def mask(r):
            return 1 / (1 + np.exp(np.clip((r - 4.5) * 2, -40, 40)))

        a, b = mask(target), mask(distance)
        contacts = np.minimum(a, b).sum() / max(np.maximum(a, b).sum(), 1e-6)
        fit = np.mean(np.exp(-((shape.min(1) / 2.2) ** 2)))
        cover = np.mean(np.exp(-((shape.min(0) / 2.2) ** 2)))
        out.append(0.5 * contacts + 0.25 * (fit + cover))
    return np.array(out)


@dataclass(frozen=True)
class MooringResult(Docked):
    direct: np.ndarray
    prior: np.ndarray


class Mooring:
    """Prepare a receptor and load the Contest ensemble once for a ligand library."""

    def __init__(self, receptor, site, *, chain=None, device="cuda", site_elements=None):
        if device not in ("cuda", "cpu"):
            raise ValueError("Use cuda or cpu for the PyTorch device")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Check the GPU and PyTorch installation."
            )
        self.site = _points(site)
        self.site_elements = site_elements
        self.device = device
        self.lib = _native.library()
        self.protein = physics._protein_rows(receptor, native=self.lib, chain=chain)
        weights = Path(__file__).resolve().parents[2] / "benchmarks/weights/contest"
        self.ranker = Ranker(weights, device=device)

    def predict(self, ccd):
        """Dock one prepared CCD and return the heavy graph and aligned pose arrays."""
        mol = heavy_graph(read_ccd(ccd)[0])
        names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
        xyz = mol.GetConformer().GetPositions()
        spec = physics._ligand_spec(ccd, names, native=self.lib)
        p, types, residues, info = self.protein
        encoded = physics.Encoded(
            p,
            spec.rows(xyz[None]),
            types,
            spec.roles,
            residues,
            info,
            names,
            spec,
            self.lib,
        )
        result = dock(
            mol,
            encoded,
            ccd,
            self.site.mean(0),
            self.ranker,
            device=self.device,
            starts=STARTS,
            steps=STEPS,
            keep=KEEP,
            radius=RADIUS,
            seed=SEED,
            shapes=conformers(mol, SHAPES),
            repair=True,
            placement_trials=PLACEMENT_TRIALS,
        )
        direct = result.scores
        prior = overlap(result.poses, self.site, p[:, :3])
        scores = (direct - direct.mean()) / max(direct.std(), 1e-6) + 6 * (
            prior - prior.mean()
        )
        if self.site_elements is not None:
            from .lodestar import rerank

            scores = rerank(mol, result.poses, scores, self.site, self.site_elements)
        if not np.isfinite(scores).all() or not np.isfinite(result.poses).all():
            raise ValueError("Mooring returned nonfinite poses or scores")
        order = np.argsort(-scores, kind="stable")
        return mol, MooringResult(
            result.poses, result.energy, scores, order, direct, prior
        )
