"""Common atom-pair energy for flexible and batched rigid search."""

import numpy as np
import torch
from torch.nn import functional as F


def build(encoded, center, radius, n, types):
    axis = torch.linspace(-radius, radius, n, device=center.device)
    points = torch.cartesian_prod(axis, axis, axis).flip(-1)
    mask = np.max(np.abs(encoded.protein[:, :3] - center.cpu().numpy()), 1) < radius + 7
    p = center.new_tensor(encoded.protein[mask])
    if not len(p):
        raise ValueError("Empty pocket")
    metal = center.new_tensor(encoded.p_types[mask] == 7)
    pxyz = p[:, :3] - center
    chunks = []
    for xyz in points.split(max(1, 2000000 // len(p))):
        d = torch.cdist(xyz, pxyz, compute_mode="donot_use_mm_for_euclid_dist")
        sw = (7 - d).clamp(0, 1)
        sw = sw.square() * (3 - 2 * sw)

        def peak(dist, mu, width):
            return (-((dist - mu) / width).square()).exp()

        polar = 1.65 * peak(d, 2.92, 0.44)
        charge = 2.4 * p[:, 10] * peak(d, 3.08, 1.35)
        zinc = 3.2 * metal * peak(d, 2.12, 0.3)
        rows = []
        for r, h, don, acc, q in types:
            gap = d - p[:, 6] - float(r)
            pair = 5.5 * F.relu(-gap - 0.24 - 0.56 * metal).square()
            pair -= 0.12 * peak(gap, 0.35, 0.88) * (1 + float(h) * p[:, 7])
            pair -= polar * (float(don) * p[:, 9] + float(acc) * p[:, 8]).clamp_max(1)
            pair += float(q) * charge - float(acc) * zinc
            rows.append((sw * pair).sum(1))
        chunks.append(torch.stack(rows))
    return torch.cat(chunks, 1).reshape(1, -1, n, n, n)
