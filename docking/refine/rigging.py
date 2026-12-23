"""Contextual pose ranking with learned cross-pose atom prototypes."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import ballast, binnacle, precision, quay, sextant


ATOM_WIDTH = 160
BOX_WIDTH = 2 * (1 + len(sextant._terms())) + 3
MARKER_WIDTH = 15
CONTEXT_WIDTH = BOX_WIDTH + MARKER_WIDTH + 2
# Raw and standardized energy, original rank, atom adjustment and movement.
METADATA_COLUMNS = (0, (BOX_WIDTH - 3) // 2, BOX_WIDTH - 3, BOX_WIDTH - 2, BOX_WIDTH - 1)


class PrototypeMessage(nn.Module):
    """Pool corresponding atom embeddings across poses in independent learned heads."""

    def __init__(self, hidden, heads):
        super().__init__()
        self.heads = heads
        self.logits = nn.Linear(hidden, heads)
        self.prototype = nn.Linear(hidden, hidden)
        self.message = nn.Linear(3 * hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, atoms, links):
        size = atoms.shape
        weights = self.logits(atoms).softmax(dim=1).unsqueeze(-1)
        # Each head pools a learned embedding subspace. The cost grows linearly
        # with the number of poses and no atom-pair pose attention is needed.
        prototypes = (weights * atoms.reshape(*size[:-1], self.heads, -1)).sum(dim=1).flatten(-2)
        relative = atoms - self.prototype(prototypes)[:, None]
        neighbors = links[:, None] @ atoms
        update = F.gelu(self.message(torch.cat((atoms, relative, neighbors), dim=-1)))
        return self.norm(atoms + update)


class AtomPrototypeRanker(nn.Module):
    def __init__(self, hidden=64, heads=4):
        super().__init__()
        if hidden % heads or hidden % 4:
            raise ValueError("The hidden width must be divisible by the prototype and pose attention heads")
        self.embedding = nn.Sequential(nn.Linear(ATOM_WIDTH, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.blocks = nn.ModuleList(PrototypeMessage(hidden, heads) for _ in range(2))
        self.attention = nn.Linear(hidden, 1)
        self.input = nn.Sequential(nn.Linear(3 * hidden + CONTEXT_WIDTH, hidden), nn.LayerNorm(hidden), nn.GELU())
        # Attention operates only on pooled pose vectors (9 or 24 tokens).
        self.pose_context = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden,
                                                       dropout=.05, activation="gelu", batch_first=True,
                                                       norm_first=True)
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def encode_atoms(self, features, links, atom_mask):
        atoms = self.embedding(features)
        for block in self.blocks:
            atoms = block(atoms, links)
        mask = atom_mask[:, None, :, None]
        mean = (atoms * mask).sum(2) / mask.sum(2).clamp_min(1)
        maximum = atoms.masked_fill(~mask, -1.e6).max(2).values
        weights = self.attention(atoms).masked_fill(~mask, -1.e6).softmax(2)
        return torch.cat((mean, maximum, (atoms * weights).sum(2)), dim=-1)

    def score_context(self, pooled, context):
        return self.output(self.pose_context(self.input(torch.cat((pooled, context), dim=-1))))

    def forward(self, features, links, atom_mask, context):
        return self.score_context(self.encode_atoms(features, links, atom_mask), context)


def normalize_context(box, marker, present, stats, metadata_available=None):
    box = ballast.normalize(box, stats["box_mean"], stats["box_scale"])
    flag = present[:, None, None].expand(-1, box.shape[1], 1)
    marker = ballast.normalize(marker, stats["marker_mean"], stats["marker_scale"]) * flag
    if metadata_available is None:
        metadata_available = torch.ones_like(present)
    metadata = metadata_available[:, None, None].expand_as(flag)
    box[..., list(METADATA_COLUMNS)] *= metadata
    return torch.cat((box, marker, flag.to(box.dtype), metadata.to(box.dtype)), dim=-1)


def common_features(atom_features, short_box, marker_geometry=None):
    atom = np.asarray(atom_features)
    box = np.asarray(short_box, dtype=np.float32)
    if (atom.ndim != 3 or not atom.shape[0] or not atom.shape[1] or atom.shape[2] != ATOM_WIDTH
            or box.shape != (len(atom), BOX_WIDTH) or not np.isfinite(atom).all()
            or not np.isfinite(box).all() or np.max(np.abs(atom)) >= 64000):
        raise ValueError("Invalid Rigging atom or box context features")
    geometry = (np.zeros((len(atom), MARKER_WIDTH), dtype=np.float32) if marker_geometry is None
                else np.asarray(marker_geometry, dtype=np.float32))
    if geometry.shape != (len(atom), MARKER_WIDTH) or not np.isfinite(geometry).all():
        raise ValueError("Invalid Rigging marker context features")
    return atom.astype(np.float16, copy=False), box, geometry


@lru_cache(maxsize=3)
def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != 1 or state.get("box_width") != BOX_WIDTH:
        raise ValueError("Incompatible Rigging checkpoint")
    model = AtomPrototypeRanker(state["hidden"], state["heads"])
    model.load_state_dict(state["weights"])
    model.eval()
    return model, state


def scores(path, atom_features, edges, short_box, marker_geometry=None, *, metadata_available=True):
    model, state = load(str(Path(path).resolve()))
    atom, box, marker = common_features(atom_features, short_box, marker_geometry)
    atom_count = atom.shape[1]
    site = marker_geometry is not None
    with torch.inference_mode():
        x = torch.from_numpy(atom.astype(np.float32))[None]
        x = ballast.normalize(x, state["atom_mean"], state["atom_scale"])
        links = torch.from_numpy(binnacle.adjacency(edges, atom_count))[None]
        mask = torch.ones((1, atom_count), dtype=torch.bool)
        context = normalize_context(torch.from_numpy(box[None]), torch.from_numpy(marker[None]),
                                    torch.tensor([site]), state, torch.tensor([metadata_available]))
        prediction = ballast.ranking_score(model(x, links, mask, context)[0]).numpy()
    if not metadata_available:
        return prediction, 0., 0.
    mode = "site" if site else "box"
    rule = state.get("by_pose_count", {}).get(mode, {}).get(str(len(atom)))
    if rule is None:
        rule = dict(penalty=state["penalties"][mode], threshold=state["thresholds"][mode])
    return prediction, float(rule["penalty"]), float(rule["threshold"])


def choose(path, atom_features, edges, short_box, marker_geometry=None, *, metadata_available=True):
    score, penalty, threshold = scores(path, atom_features, edges, short_box, marker_geometry,
                                       metadata_available=metadata_available)
    adjusted = score - penalty * np.log1p(np.arange(len(score)))
    best = int(np.argmax(adjusted))
    return best if adjusted[best] - adjusted[0] >= threshold else 0


def coordinate_contexts(receptor, ligand, names, poses, elements, energy=None, atom_adjustment=None, displacement=None,
                        *, native, marker=None, marker_elements=None, chain=None):
    """Share native atom and interaction features between Rigging and Ballast."""
    xyz = np.asarray(poses)
    metadata_available = all(value is not None for value in (energy, atom_adjustment, displacement))
    if not metadata_available:
        if any(value is not None for value in (energy, atom_adjustment, displacement)):
            raise ValueError("Supply all shortlist metadata or omit it entirely")
        energy, atom_adjustment, displacement = (np.zeros(len(xyz)) for _ in range(3))
    energy, atom_adjustment, displacement = map(np.asarray, (energy, atom_adjustment, displacement))
    if any(value.shape != (len(xyz),) or not np.isfinite(value).all()
           for value in (energy, atom_adjustment, displacement)):
        raise ValueError("Saved shortlist metadata must contain original energy, adjustment and displacement per pose")
    atom, edges = binnacle.atom_features(receptor, ligand, names, xyz, native=native, chain=chain)
    physical = precision.physics.encode(receptor, ligand, names, xyz, native=native, chain=chain).matrix()
    short_box = quay.shortlist_features(xyz, elements, energy, physical, atom_adjustment, displacement)
    geometry = None
    ballast_context = short_box if metadata_available else None
    if marker is not None:
        if marker_elements is None:
            raise ValueError("Site geometry requires marker elements")
        if metadata_available:
            ballast_context = quay.shortlist_features(xyz, elements, energy, physical, atom_adjustment, displacement,
                                                       marker, marker_elements)
            geometry = ballast_context[:, :MARKER_WIDTH]
        else:
            from . import flotilla
            geometry = flotilla.marker_features(xyz, elements, marker, marker_elements)
    return atom, edges, short_box, geometry, ballast_context


def coordinate_features(receptor, ligand, names, poses, elements, energy=None, atom_adjustment=None, displacement=None,
                        *, native, marker=None, marker_elements=None, chain=None):
    """Recompute the exact final-shortlist feature definitions for saved XYZ and metadata."""
    return coordinate_contexts(receptor, ligand, names, poses, elements, energy, atom_adjustment, displacement,
                               native=native, marker=marker, marker_elements=marker_elements, chain=chain)[:4]
