"""Compact atom-context student for the native shortlist teachers."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import ballast, binnacle, rigging


class CompactRanker(nn.Module):
    """One atom message block and linear-cost cross-pose pooling."""

    def __init__(self, hidden=24, heads=4):
        super().__init__()
        if hidden % heads or heads < 2:
            raise ValueError("Hidden width must be divisible by the prototype heads")
        self.heads = heads
        self.embedding = nn.Sequential(nn.Linear(rigging.ATOM_WIDTH, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.message = rigging.PrototypeMessage(hidden, heads)
        self.attention = nn.Linear(hidden, 1)
        self.pose = nn.Sequential(nn.Linear(3 * hidden + rigging.CONTEXT_WIDTH, hidden),
                                  nn.LayerNorm(hidden), nn.GELU())
        self.pose_logits = nn.Linear(hidden, heads)
        self.pose_prototype = nn.Linear(hidden, hidden)
        self.output = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, features, links, atom_mask, context):
        atoms = self.message(self.embedding(features), links)
        mask = atom_mask[:, None, :, None]
        mean = (atoms * mask).sum(2) / mask.sum(2).clamp_min(1)
        maximum = atoms.masked_fill(~mask, -1.e6).max(2).values
        weights = self.attention(atoms).masked_fill(~mask, -1.e6).softmax(2)
        pose = self.pose(torch.cat((mean, maximum, (atoms * weights).sum(2), context), dim=-1))
        # The context uses a fixed number of softmax-pooled pose prototypes,
        # avoiding all-pairs attention and retaining input-order equivariance.
        weights = self.pose_logits(pose).softmax(1).unsqueeze(-1)
        prototype = (weights * pose.reshape(*pose.shape[:-1], self.heads, -1)).sum(1).flatten(-2)
        relative = pose - self.pose_prototype(prototype)[:, None]
        return self.output(torch.cat((pose, relative), dim=-1))


@lru_cache(maxsize=3)
def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("kind") != "sloop" or state.get("version") != 1 or state.get("box_width") != rigging.BOX_WIDTH:
        raise ValueError("Incompatible Sloop checkpoint")
    model = CompactRanker(state["hidden"], state["heads"])
    model.load_state_dict(state["weights"])
    model.eval()
    return model, state


def scores(path, atom_features, edges, short_box, marker_geometry=None):
    model, state = load(str(Path(path).resolve()))
    atom, box, marker = rigging.common_features(atom_features, short_box, marker_geometry)
    site = marker_geometry is not None
    with torch.inference_mode():
        x = ballast.normalize(torch.from_numpy(atom.astype(np.float32))[None], state["atom_mean"], state["atom_scale"])
        links = torch.from_numpy(binnacle.adjacency(edges, atom.shape[1]))[None]
        mask = torch.ones((1, atom.shape[1]), dtype=torch.bool)
        context = rigging.normalize_context(torch.from_numpy(box[None]), torch.from_numpy(marker[None]),
                                            torch.tensor([site]), state)
        prediction = ballast.ranking_score(model(x, links, mask, context)[0]).numpy()
    mode = "site" if site else "box"
    rule = state.get("by_pose_count", {}).get(mode, {}).get(str(len(atom)))
    if rule is None:
        rule = dict(penalty=state["penalties"][mode], threshold=state["thresholds"][mode])
    return prediction, float(rule["penalty"]), float(rule["threshold"])


def choose(path, atom_features, edges, short_box, marker_geometry=None):
    score, penalty, threshold = scores(path, atom_features, edges, short_box, marker_geometry)
    adjusted = score - penalty * np.log1p(np.arange(len(score)))
    best = int(np.argmax(adjusted))
    return best if adjusted[best] - adjusted[0] >= threshold else 0
