"""Atom-graph pose scoring over local chemistry and receptor-facing features."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .choice import _native
from .choice._environment import AtomEnvironment


def atom_features(receptor, ligand, names, poses, *, native, chain=None):
    environment = AtomEnvironment.from_files(receptor, ligand, chain=chain)
    features = _native.transform(_native.kernels(native), environment, np.asarray(poses), names, 1)
    edges = environment.ligand.edges
    if not np.isfinite(features).all() or np.max(np.abs(features)) >= 64000:
        raise ValueError("Invalid local atom-environment features")
    return features, edges


def adjacency(edges, atoms):
    links = np.zeros((atoms, atoms), dtype=np.float32)
    links[edges[:, 0], edges[:, 1]] = links[edges[:, 1], edges[:, 0]] = 1
    return links / np.maximum(links.sum(1, keepdims=True), 1)


class GraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, value, links):
        neighbors = links[:, None] @ value
        return self.norm(value + self.update(torch.cat((value, neighbors), dim=-1)))


class AtomPoseRanker(nn.Module):
    def __init__(self, width=160, hidden=64):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.blocks = nn.ModuleList(GraphBlock(hidden) for _ in range(3))
        self.attention = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.Linear(hidden * 3 + 2, hidden), nn.GELU(), nn.Dropout(.1), nn.Linear(hidden, 3))

    def forward(self, features, links, atom_mask, energies):
        atoms = self.embedding(features)
        for block in self.blocks:
            atoms = block(atoms, links)
        mask = atom_mask[:, None, :, None]
        mean = (atoms * mask).sum(2) / mask.sum(2).clamp_min(1)
        maximum = atoms.masked_fill(~mask, -1.e6).max(2).values
        weights = torch.softmax(self.attention(atoms).masked_fill(~mask, -1.e6), dim=2)
        weighted = (atoms * weights).sum(2)
        return self.head(torch.cat((mean, maximum, weighted, energies), dim=-1))


@lru_cache(maxsize=2)
def load(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = AtomPoseRanker(len(checkpoint['mean']))
    model.load_state_dict(checkpoint['weights'])
    model.eval()
    return model, checkpoint


def scores(path, features, edges, energies):
    model, checkpoint = load(str(Path(path).resolve()))
    with torch.inference_mode():
        x = torch.from_numpy(np.asarray(features, dtype=np.float32))
        x = ((x - checkpoint['mean']) / checkpoint['scale']).clamp(-8, 8)
        atoms = x.shape[1]
        e = torch.as_tensor(energies, dtype=torch.float32) / atoms
        value = torch.stack((e, (e - e.mean()) / e.std(unbiased=False).clamp_min(.04)), dim=-1)
        links = torch.from_numpy(adjacency(edges, atoms))[None]
        mask = torch.ones((1, atoms), dtype=torch.bool)
        predictions = []
        for start in range(0, len(x), 64):
            batch = slice(start, start + 64)
            prediction = model(x[None, batch], links, mask, value[None, batch])[0]
            predictions.append(prediction[:, 0] + .4 * prediction[:, 1])
        return torch.cat(predictions).numpy(), float(checkpoint['penalty'])
