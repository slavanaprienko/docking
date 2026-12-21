"""Encode fresh candidate poses and rank with trained Contest networks."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from scipy.spatial import cKDTree
from . import _ligand, _contacts, _relief
from .contest import Contest


def features(encoded, ccd, xyz, *, crop_poses=None, workers=1):
    """Build training-compatible atom features in encoded heavy-atom order."""
    xyz = np.asarray(xyz, dtype=float)
    if (
        xyz.ndim != 3
        or xyz.shape[1:] != (len(encoded.names), 3)
        or not len(xyz)
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Expected nonempty finite pose coordinates")
    crop = xyz if crop_poses is None else np.asarray(crop_poses, dtype=float)
    if crop.ndim != 3 or crop.shape[1:] != xyz.shape[1:] or not len(crop):
        raise ValueError("Invalid pocket crop poses")
    mol = _ligand.encode(ccd, tuple(encoded.names))
    p = encoded.protein
    kinds = np.asarray(
        ["|".join((r["residue"], r["name"], r["element"])) for r in encoded.atom_info]
    )
    near = np.isfinite(
        cKDTree(crop.reshape(-1, 3)).query(p[:, :3], distance_upper_bound=11.5)[0]
    )
    if not near.any():
        near[:] = True
    env = dict(
        p=p[near, :3],
        roles=encoded.p_types[near],
        properties=p[near, 3:].astype("e").astype(float),
        ids=encoded.residues[near],
        kinds=kinds[near],
        ligand_cif=ccd,
        l_names=tuple(encoded.names),
        l_roles=encoded.l_types,
        l_props=encoded.ligand[0, :, 6:].astype("e").astype(float),
    )
    if workers < 1:
        raise ValueError("Expected a positive number of CPU workers")
    contacts = _contacts.prepare(mol, env)
    relief = _relief.prepare(mol, env)

    def extract(block):
        core, extra = contacts.transform(block, extensions=True, batch_size=96)
        rigid = relief.encode(block)
        s = np.concatenate([core, extra, rigid.scalar], axis=2)
        if s.shape != (*block.shape[:2], 222) or not np.isfinite(s).all():
            raise ValueError("Invalid Contest channels")
        return np.rint(np.arcsinh(2.5 * s).clip(-6.0, 6.0) * (127.0 / 6.0)).astype(
            np.int8
        )

    parts = min(workers, max(1, len(xyz) // 96))
    if parts == 1:
        scalar = extract(xyz)
    else:
        with ThreadPoolExecutor(parts) as pool:
            scalar = np.concatenate(list(pool.map(extract, np.array_split(xyz, parts))))
    adj = np.zeros((len(mol.names),) * 2, float)
    if len(mol.bonds):
        i, j = mol.bonds.T
        adj[i, j] = adj[j, i] = 1.0
    return dict(
        scalar=scalar,
        pos=(xyz - xyz[:24].mean((0, 1))).astype("f"),
        lig=mol.features.astype("e"),
        adj=(adj / np.maximum(1.0, adj.sum(1, keepdims=True))).astype("e"),
    )


class Ranker:
    """Load the three pilot checkpoints once per process."""

    def __init__(self, folder, *, device="cpu"):
        self.device = device
        self.models = []
        for seed in (41, 113, 997):
            checkpoint = torch.load(
                Path(folder) / f"contest-{seed}.pt",
                map_location="cpu",
                weights_only=True,
            )
            if checkpoint["seed"] != seed or checkpoint["epochs"] != 12:
                raise ValueError("Unexpected Contest checkpoint")
            width = checkpoint.get("width", 64)
            if width not in (64, 512) or (
                self.models and width != self.models[0].scalar.out_features
            ):
                raise ValueError("Invalid or inconsistent Contest width")
            from .spatial import SpatialContest

            cls = {"contest": Contest, "spatial": SpatialContest}.get(
                checkpoint.get("architecture", "contest")
            )
            if cls is None or (self.models and type(self.models[0]) is not cls):
                raise ValueError("Unexpected or mixed Contest architecture")
            model = cls(width=width)
            model.load_state_dict(checkpoint["state"])
            self.models.append(model.to(device).eval())

    def _tensors(self, row):
        scalar, lig, adj, pos = [
            torch.as_tensor(row[k], device=self.device, dtype=torch.float)
            for k in ("scalar", "lig", "adj", "pos")
        ]
        return scalar / 127, lig, adj, pos

    def _predict(self, scalar, lig, adj, pos):
        batch = len(scalar)
        mask = torch.ones((batch, len(lig)), device=self.device, dtype=torch.bool)
        x = scalar, lig.expand(batch, -1, -1), adj.expand(batch, -1, -1), pos, mask
        return torch.stack([m(*x)[0] for m in self.models]).mean(0)

    @torch.inference_mode()
    def scores(self, row, *, prior=0.5):
        """Higher is better. Use prior=0 for unordered inputs."""
        scalar, lig, adj, pos = self._tensors(row)
        scores = self._predict(scalar[None], lig, adj, pos[None])[0].cpu().numpy()
        if not np.isfinite(scores).all() or not np.isfinite(prior):
            raise ValueError("Nonfinite score")
        return scores - prior * np.log1p(np.arange(len(scores)))

    @torch.inference_mode()
    def pooled_scores(self, row, seed=17, *, batch_size=32):
        """Keep all inputs on device across two shuffled rounds."""
        scalar, lig, adj, pos = self._tensors(row)
        count = len(scalar)
        if not count or batch_size < 1:
            raise ValueError("Invalid batch")
        rng = np.random.default_rng(seed)
        scores = torch.zeros(count, device=self.device)
        for _ in range(2):
            groups = np.array_split(rng.permutation(count), (count + 23) // 24)
            for width in sorted(set(map(len, groups))):
                indices = np.stack([ix for ix in groups if len(ix) == width])
                for ix in torch.as_tensor(indices, device=self.device).split(
                    batch_size
                ):
                    scores[ix] += self._predict(scalar[ix], lig, adj, pos[ix]) / 2
        result = scores.cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite score")
        return result


def tournament(ranker, encoded, ccd, poses, *, keep=24, seed=17, workers=1):
    """Compare two shuffles before pruning to distinct poses."""
    if not len(poses) or keep < 1:
        raise ValueError("Empty candidate pool")
    row = features(encoded, ccd, poses, workers=workers)
    scores = ranker.pooled_scores(row, seed)
    return diverse(poses, np.argsort(-scores, kind="stable"), keep)


def diverse(poses, indices, keep):
    """Keep the earliest candidates separated by at least one angstrom."""
    selected = []
    for i in indices:
        if selected and np.any(
            np.square(poses[selected] - poses[i]).sum(-1).mean(-1) < 1
        ):
            continue
        selected.append(i)
        if len(selected) == keep:
            break
    return np.array(selected)
