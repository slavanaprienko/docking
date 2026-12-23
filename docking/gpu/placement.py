"""Pick rigid starting transforms independently for each sampled torsion state."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def compete(base, torsions, x, fields, index, radius, trials, rng):
    """Keep one pose per trajectory, always including the original transform.

    Initial clashes are expected before minimization. Bound their contribution
    before local averaging so a single close atom cannot dominate choice of
    orientation. The subsequent optimizer uses the unmodified potential.
    """
    if not isinstance(trials, int) or not 2 <= trials <= 256:
        raise ValueError("Expected 2 to 256 rigid placement trials")
    grid = F.avg_pool3d(
        fields.clamp_max(2.0), 3, stride=1, padding=1, count_include_pad=False
    )
    grid = grid[0].index_select(0, index)[:, None]
    selected = x.clone()
    batch = max(1, 1000000 // (base.shape[1] * trials))
    for start in range(0, len(x), batch):
        block = slice(start, start + batch)
        initial = x[block]
        lig = torsions.apply(base[block], initial[:, 7:])
        lig = (lig - lig.mean(dim=1, keepdim=True))[:, None]
        choices = initial.new_tensor(rng.standard_normal((len(initial), trials, 7)))
        choices[:, :, :3] *= 1.6
        choices[:, :, 3:7] = F.normalize(choices[:, :, 3:7], dim=-1)
        choices[:, 0] = initial[:, :7]
        q = choices[:, :, None, 3:7]
        v = q[..., 1:]
        cross = torch.linalg.cross(v, lig)
        xyz = (
            lig
            + 2 * (cross * q[..., :1] + torch.linalg.cross(v, cross))
            + choices[:, :, None, :3]
        )
        samples = F.grid_sample(
            grid,
            (xyz / radius).permute(2, 0, 1, 3)[:, None],
            padding_mode="border",
            align_corners=True,
        )
        score = samples[:, 0, 0].sum(0) + 5 * F.relu(xyz.abs() - radius).square().sum(
            (2, 3)
        )
        selected[block, :7] = choices[
            torch.arange(len(initial), device=x.device), score.argmin(dim=1)
        ]
    return selected
