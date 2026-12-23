"""Contextual atom-graph ranking of competing docking poses."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .binnacle import adjacency


class PoseHead(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(3 * hidden + width, hidden),
                                   nn.LayerNorm(hidden), nn.GELU())
        self.context = nn.TransformerEncoderLayer(hidden, nhead=4,
                                                 dim_feedforward=2 * hidden,
                                                 dropout=.1, activation="gelu",
                                                 batch_first=True, norm_first=True)
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden),
                                    nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, atoms, context):
        embedded = self.input(torch.cat((atoms, context), dim=-1))
        return self.output(self.context(embedded))


class AtomContextRanker(nn.Module):
    """Share receptor-facing chemistry across separate site and box scorers."""

    def __init__(self, atom_width, site_width, box_width, hidden=64):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(atom_width, hidden),
                                       nn.LayerNorm(hidden), nn.GELU())
        self.message = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)
        self.attention = nn.Linear(hidden, 1)
        self.site = PoseHead(site_width, hidden)
        self.box = PoseHead(box_width, hidden)

    def forward(self, features, links, atom_mask, site=None, box=None):
        atoms = self.embedding(features)
        # Each candidate uses the same molecular graph and atom order. Comparing
        # one atom across the shortlist highlights contacts that only one pose makes.
        relative = atoms - atoms.mean(dim=1, keepdim=True)
        neighbors = links[:, None] @ atoms
        update = self.message(torch.cat((atoms, relative, neighbors), dim=-1))
        atoms = self.norm(atoms + update)
        mask = atom_mask[:, None, :, None]
        mean = (atoms * mask).sum(2) / mask.sum(2).clamp_min(1)
        maximum = atoms.masked_fill(~mask, -1.e6).max(2).values
        weights = torch.softmax(self.attention(atoms).masked_fill(~mask, -1.e6), dim=2)
        weighted = (atoms * weights).sum(2)
        summary = torch.cat((mean, maximum, weighted), dim=-1)
        outputs = {}
        if site is not None:
            outputs["shortlist"] = self.site(summary, site)
        if box is not None:
            outputs["short_box"] = self.box(summary, box)
        return outputs


def ranking_score(prediction):
    return prediction[..., 0] + .4 * prediction[..., 1]


def normalize(value, mean, scale):
    return ((value - mean) / scale).clamp(-8, 8)


@lru_cache(maxsize=3)
def load(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = AtomContextRanker(len(state["atom_mean"]), len(state["shortlist_mean"]),
                              len(state["short_box_mean"]), hidden=state["hidden"])
    model.load_state_dict(state["weights"])
    model.eval()
    return model, state


def scores(path, atom_features, edges, features, *, site):
    model, state = load(str(Path(path).resolve()))
    category = "shortlist" if site else "short_box"
    with torch.inference_mode():
        atoms = torch.as_tensor(np.asarray(atom_features, dtype=np.float32))
        values = torch.as_tensor(np.asarray(features, dtype=np.float32))
        atoms = normalize(atoms, state["atom_mean"], state["atom_scale"])
        values = normalize(values, state[category + "_mean"], state[category + "_scale"])
        links = torch.from_numpy(adjacency(edges, atoms.shape[1]))[None]
        mask = torch.ones((1, atoms.shape[1]), dtype=torch.bool)
        kwargs = {"site" if site else "box": values[None]}
        output = model(atoms[None], links, mask, **kwargs)[category][0]
        return ranking_score(output).numpy(), float(state["penalties"][category]), float(state["thresholds"][category])


def choose(path, atom_features, edges, features, *, site):
    values, penalty, threshold = scores(path, atom_features, edges, features, site=site)
    adjusted = values - penalty * np.log1p(np.arange(len(values)))
    best = int(np.argmax(adjusted))
    return best if adjusted[best] - adjusted[0] >= threshold else 0


def ensemble_choice(rankings, *, threshold=.15):
    """Choose from equally weighted, standardized model scores and rank costs."""
    from .precision import _scaled

    adjusted = [_scaled(values - penalty * np.log1p(np.arange(len(values))), .2)
                for values, penalty, _ in rankings]
    average = np.mean(adjusted, axis=0)
    best = int(np.argmax(average))
    return best if average[best] - average[0] >= threshold else 0
