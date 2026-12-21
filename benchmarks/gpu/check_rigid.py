"""Check saved poses against the original geometry and CPU interpolation."""

from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import map_coordinates
import torch
from fixed_dock.gpu.grid_energy import build


def check(bank, results, *, flexible=False):
    for receptor in sorted(bank.glob("*_receptor.npz")):
        name = receptor.stem.removesuffix("_receptor")
        with (
            np.load(receptor) as z,
            np.load(bank / (name + ".npz")) as f,
            np.load(results / (name + ".npz")) as out,
        ):
            enc = SimpleNamespace(protein=z["protein"], p_types=z["p_types"])
            origin = torch.tensor(z["center"], dtype=torch.float)
            field = build(enc, origin, 10.0, 33, f["types"])[0].numpy()
            xyz = out["best"].astype(float) - origin.numpy()
            mask = f["mask"]
            p = f["xyz"].astype(float)
            np.testing.assert_array_equal(out["ids"], f["ids"])
            np.testing.assert_array_equal(out["n"], mask.sum(1))
            strain = np.zeros(len(mask))
            if flexible:
                # Rotation about a single bond preserves both bond lengths and
                # distances across a bond angle. Recalculate clashes in float64.
                err = 0.0
                local, limit = f["local"], f["limits"]
                for start in range(0, len(mask), 128):
                    sl = slice(start, start + 128)

                    def distances(a):
                        return np.linalg.norm(a[:, None] - a[:, :, None], axis=-1)

                    d = distances(xyz[sl])
                    err = max(err, np.max(abs(d - distances(p[sl]))[local[sl]]))
                    strain[sl] = 4 * np.square(np.maximum(limit[sl] - d, 0)).sum((1, 2))
            else:
                # Verify a proper rotation and translation for every saved ligand.
                centered = (
                    xyz
                    - (xyz * mask[..., None]).sum(1, keepdims=True)
                    / out["n"][:, None, None]
                ) * mask[..., None]
                u, _, vt = np.linalg.svd(p.transpose(0, 2, 1) @ centered)
                u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
                err = np.linalg.norm(p @ u @ vt - centered, axis=2).max()
            if not np.isfinite(err) or err > 0.0002:
                raise ValueError((name, err))
            points = xyz[mask]
            channels = f["idx"][mask]
            coords = (points[:, ::-1] + 10) * 1.6
            vals = np.empty(len(points))
            for i, g in enumerate(field):
                use = channels == i
                vals[use] = map_coordinates(g, coords[use].T, order=1, mode="nearest")
            total = np.zeros(mask.shape)
            total[mask] = vals + 5 * np.square(np.maximum(abs(points) - 10, 0)).sum(1)
            delta = abs(total.sum(1) + strain - out["energy"][:, 0])
            if not np.isfinite(delta).all() or delta.max() > 0.02:
                raise ValueError((name, delta.max()))
            print(name, len(mask), err, delta.max(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--flexible", action="store_true")
    args = parser.parse_args()
    check(args.bank, args.results, flexible=args.flexible)
