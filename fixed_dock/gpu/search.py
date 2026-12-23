"""Batched known-pocket search. Lower energies are preferred, in arbitrary units."""

from hashlib import sha256
import numpy as np
import torch
from torch.nn import functional as F
from rdkit import Chem
from .torsions import Torsions
from .grid_energy import build as _build


class PocketGrid:
    """Reuse exact atom-type grids on one device within a single screening worker.

    Changing the receptor, grid bounds or device clears the cached fields.
    The cache only retains the most recent pocket and is not thread-safe.
    """

    def __init__(self, capacity=128):
        if capacity < 1:
            raise ValueError("Empty cache")
        self.capacity = capacity
        self._key = None
        self._grids = {}
        self._shell_key = None
        self._shell = None

    def _shell_field(self, encoded, center, radius, n, weights):
        """Keep one extra 10-channel field for the current physical grid."""
        from .shells import field

        values = np.asarray(weights, dtype=float)
        if values.shape != (3, 10, 10, 9):
            raise ValueError("Invalid shell weight dimensions")
        key = (
            self._key,
            sha256(np.ascontiguousarray(encoded.p_types, dtype=np.int64)).digest(),
            sha256(np.ascontiguousarray(values)).digest(),
        )
        if self._shell_key != key:
            grid = field(encoded, center.cpu().numpy(), radius, n, values)
            self._shell = center.new_tensor(grid)
            self._shell_key = key
        return self._shell

    def fields(self, encoded, center, radius, n, types):
        key = (
            center.device,
            center.dtype,
            n,
            radius,
            tuple(center.tolist()),
            sha256(np.ascontiguousarray(encoded.protein, dtype=np.float64)).digest(),
            sha256(np.ascontiguousarray(encoded.p_types == 7)).digest(),
        )
        if self._key != key:
            self._grids.clear()
            self._shell_key = self._shell = None
            self._key = key
        keys = list(map(tuple, types))
        if len(keys) > self.capacity:
            return _build(encoded, center, radius, n, types)
        missing = [k for k in keys if k not in self._grids]
        if missing:
            fresh = _build(encoded, center, radius, n, missing)
            # Clone channels to avoid retaining a larger grid after eviction.
            for k, field in zip(missing, fresh[0], strict=True):
                self._grids[k] = field.clone()
            for k in list(self._grids):
                if len(self._grids) <= self.capacity:
                    break
                if k not in keys:
                    del self._grids[k]
        return torch.stack([self._grids[k] for k in keys])[None]


def _fields(encoded, center, radius, n, cache=None):
    types, index = np.unique(encoded.ligand[0, :, 6:], axis=0, return_inverse=True)
    index = torch.as_tensor(index.reshape(-1), device=center.device)
    builder = _build if cache is None else cache.fields
    return builder(encoded, center, radius, n, types), index


def search(
    mol,
    encoded,
    center,
    *,
    device="cuda",
    starts=512,
    steps=60,
    seed=17,
    radius=10.0,
    n=33,
    keep=9,
    return_all=False,
    shapes=None,
    cache=None,
    shell_weights=None,
    direct=False,
    capture=False,
    placement_trials=1,
    select_starts=None,
    probe_steps=0,
):
    """Use the first conformer unless an explicit shape bank is supplied. Pass a heavy graph in encoded atom order.
    Returns sorted energies and coordinates, with up to keep distinct poses.
    With return_all=True return the best step of every start in energy order.
    Optional shell_weights add direction-sensitive learned contacts to the energy.
    Optional select_starts receives detached best coordinates and energies after
    probe_steps updates. It returns unique indices to continue with intact optimizer state.
    Distinctness uses 1 A direct RMSD without symmetry correction.
    """
    if not (starts >= keep >= 1 and steps >= 0 and radius > 0 and n >= 3):
        raise ValueError("Invalid search parameters")
    if (
        not isinstance(probe_steps, int)
        or not 0 <= probe_steps <= steps
        or (probe_steps and select_starts is None)
    ):
        raise ValueError("Invalid probe length")
    if mol.GetNumAtoms() != encoded.ligand.shape[1] or any(
        a.GetAtomicNum() == 1 for a in mol.GetAtoms()
    ):
        raise ValueError("Heavy atom count mismatch")
    if all(a.HasProp("ccd_name") for a in mol.GetAtoms()) and tuple(
        a.GetProp("ccd_name") for a in mol.GetAtoms()
    ) != tuple(encoded.names):
        raise ValueError("Ligand order mismatch")
    origin = torch.tensor(center, device=device, dtype=torch.float32)
    if origin.shape != (3,) or not torch.isfinite(origin).all():
        raise ValueError("Expected finite center")
    fields, index = _fields(encoded, origin, radius, n, cache)
    if shell_weights is not None:
        from .shells import field

        roles = np.asarray(encoded.l_types)
        if (
            roles.shape != (mol.GetNumAtoms(),)
            or roles.dtype.kind not in "iu"
            or roles.min() < 0
            or roles.max() >= 10
        ):
            raise ValueError("Invalid ligand roles")
        values = (
            origin.new_tensor(
                field(encoded, origin.cpu().numpy(), radius, n, shell_weights)
            )
            if cache is None
            else cache._shell_field(encoded, origin, radius, n, shell_weights)
        )
        # Numeric atom properties can coincide for distinct chemical roles.
        # Split their shared physical channel only when the learned field differs.
        channels, inverse = np.unique(
            np.column_stack([index.cpu().numpy(), roles]), axis=0, return_inverse=True
        )
        ids = torch.as_tensor(channels, dtype=torch.long, device=origin.device)
        fields = (fields[0][ids[:, 0]] - values[ids[:, 1]])[None]
        index = torch.as_tensor(inverse.reshape(-1), device=origin.device)
    torsions = Torsions(mol, device=device)
    if shapes is None:
        shapes = encoded.ligand[:1, :, :3]
    bank = origin.new_tensor(shapes)
    if (
        bank.ndim != 3
        or bank.shape[1:] != (mol.GetNumAtoms(), 3)
        or not len(bank)
        or not torch.isfinite(bank).all()
    ):
        raise ValueError("Expected finite heavy atom conformers")
    # Give each shape a starting pair with and without randomized torsions.
    base = bank[(torch.arange(starts, device=device) // 2) % len(bank)]
    radii = origin.new_tensor(encoded.ligand[0, :, 6])
    i, j = torch.as_tensor(
        np.array(np.where(np.triu(Chem.GetDistanceMatrix(mol) > 3))), device=device
    )
    limit = 0.8 * (radii[i] + radii[j])
    # Shared CPU random stream for paired CPU/GPU tests.
    rng = np.random.default_rng(seed)
    init = rng.standard_normal((starts, 7 + torsions.count))
    init[:, :3] *= 1.6
    init[:, 3:7] /= np.linalg.norm(init[:, 3:7], axis=1, keepdims=True)
    init[::2, 7:] = 0
    x = origin.new_tensor(init)
    if placement_trials != 1:
        from .placement import compete

        x = compete(base, torsions, x, fields, index, radius, placement_trials, rng)
    x.requires_grad_()
    rate = origin.new_tensor([0.16] * 3 + [0.04] * 4 + [0.08] * torsions.count)
    if direct:
        # The batch dimension selects an atom's field once, outside the loop.
        fields = fields[0].index_select(0, index)[:, None]
    m = torch.zeros_like(x)
    v = torch.zeros_like(x)
    best = origin.new_full((starts,), float("inf"))
    poses = torch.zeros_like(base)

    def step(factor):
        nonlocal x
        lig = torsions.apply(base, x[:, 7:])
        lig = lig - lig.mean(1, keepdim=True)
        q = F.normalize(x[:, None, 3:7], dim=-1)
        axis = q[..., 1:].expand_as(lig)
        a = torch.linalg.cross(axis, lig)
        xyz = lig + 2 * (a * q[..., :1] + torch.linalg.cross(axis, a)) + x[:, None, :3]
        if direct:
            values = F.grid_sample(
                fields,
                (xyz / radius).transpose(0, 1)[:, None, None, :, :],
                padding_mode="border",
                align_corners=True,
            )
            energy = values[:, 0, 0, 0, :].T.contiguous().sum(1)
        else:
            values = F.grid_sample(
                fields,
                (xyz / radius)[None, None],
                padding_mode="border",
                align_corners=True,
            )[0, :, 0]
            energy = values.gather(0, index[None, None].expand(1, starts, -1))[0].sum(1)
        energy = energy + 5 * F.relu(xyz.abs() - radius).square().sum((1, 2))
        energy = energy + 4 * F.relu(
            limit - (lig[:, i] - lig[:, j]).norm(dim=-1)
        ).square().sum(1)
        with torch.no_grad():
            wins = energy < best
            best.copy_(torch.where(wins, energy, best))
            poses.copy_(torch.where(wins[:, None, None], xyz, poses))
        if factor is None:
            return
        (grad,) = torch.autograd.grad(energy.sum(), x)
        with torch.no_grad():
            m.copy_(0.9 * m + 0.1 * grad)
            v.copy_(0.999 * v + 0.001 * grad.square())
            x -= factor * rate * m / (v.sqrt() + 1e-8)

    factors = [
        (1 - 0.9 * t / steps) * (1 - 0.999 ** (t + 1)) ** 0.5 / (1 - 0.9 ** (t + 1))
        for t in range(steps)
    ]
    if select_starts is not None:
        for factor in factors[:probe_steps]:
            step(factor)
        step(None)
        with torch.no_grad():
            chosen = select_starts(poses + origin, best.clone())
            ids = torch.as_tensor(chosen, device=origin.device)
            if (
                ids.ndim != 1
                or ids.dtype not in (torch.int32, torch.int64)
                or not keep <= len(ids) <= starts
                or ids.min() < 0
                or ids.max() >= starts
                or ids.unique().numel() != len(ids)
            ):
                raise ValueError("Expected distinct valid trajectory indices")
            base, x, m, v, best, poses = [
                z.index_select(0, ids) for z in (base, x, m, v, best, poses)
            ]
        x.requires_grad_()
        starts = len(ids)
        factors = factors[probe_steps:]
        steps -= probe_steps
    if capture and not origin.is_cuda:
        raise ValueError("Graph capture requires CUDA")
    if capture and steps > 3:
        # Warm up on a side stream. Replay the same operations with mutable
        # state and an on-device step counter, including the captured step.
        stream = torch.cuda.Stream(device=origin.device)
        parent = torch.cuda.current_stream(origin.device)
        stream.wait_stream(parent)
        with torch.cuda.stream(stream):
            schedule = origin.new_tensor(factors)
            counter = torch.zeros(1, dtype=torch.long, device=device)

            def update():
                step(schedule.index_select(0, counter))
                counter.add_(1)

            for _ in range(3):
                update()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                update()
            for _ in range(steps - 3):
                graph.replay()
        parent.wait_stream(stream)
    else:
        for factor in factors:
            step(factor)
    step(None)
    if return_all:
        ids = best.argsort(stable=True)
        ids = ids[best[ids].isfinite()]
        return best[ids], poses[ids] + origin
    scores = []
    chosen = []
    for _ in range(keep):
        idx = best.argmin().view(1)
        pose = poses.index_select(0, idx)
        chosen.append(pose)
        scores.append(best.index_select(0, idx))
        best = best.masked_fill(
            (poses - pose).square().sum(-1).mean(-1) < 1, float("inf")
        )
    scores = torch.cat(scores)
    ok = scores.isfinite()
    return scores[ok], torch.cat(chosen)[ok] + origin
