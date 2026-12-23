"""A compact attention model for selecting among a full docking shortlist."""
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn


class PoseSelector(nn.Module):
    def __init__(self, width, hidden=96):
        super().__init__()
        self.embedding = nn.Sequential(nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                       nn.Linear(hidden, hidden))
        layer = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=hidden * 2,
                                           dropout=.1, activation='gelu', batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 2), nn.GELU(),
                                  nn.Linear(hidden // 2, 3))

    def forward(self, features):
        return self.head(self.context(self.embedding(features)))


@lru_cache(maxsize=4)
def load(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = PoseSelector(len(checkpoint['mean']))
    model.load_state_dict(checkpoint['weights'])
    model.eval()
    return model, checkpoint


def scores(path, features):
    model, checkpoint = load(str(Path(path).resolve()))
    with torch.inference_mode():
        values = torch.as_tensor(features, dtype=torch.float32)
        normalized = ((values - checkpoint['mean']) / checkpoint['scale']).clamp(-8, 8)
        prediction = model(normalized[None])[0]
        return (prediction[:, 0] + .4 * prediction[:, 1]).numpy(), float(checkpoint['rank_penalty'])
