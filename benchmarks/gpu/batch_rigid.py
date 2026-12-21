"""Run a prepared rigid or flexible screening bank with no activity labels."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import torch
from fixed_dock.gpu.grid_energy import build
from fixed_dock.gpu.batch_rigid import place, sample


def run(folder, output, device, *, starts=256, steps=48, batch=64, flexible=False):
    output.mkdir(exist_ok=False)
    torsion_rng = np.random.default_rng(1771)
    rng = np.random.default_rng(711)
    for receptor in sorted(folder.glob("*_receptor.npz")):
        name = receptor.stem.removesuffix("_receptor")
        start = perf_counter()
        with np.load(receptor) as z, np.load(folder / (name + ".npz")) as f:
            enc = SimpleNamespace(protein=z["protein"], p_types=z["p_types"])
            origin = torch.as_tensor(z["center"], device=device, dtype=torch.float)
            grid = build(enc, origin, 10.0, 33, f["types"])[0]
            shell = origin.new_tensor(z["shell"])
            data = {
                k: torch.as_tensor(f[k], device=device)
                for k in ("xyz", "mask", "roles", "idx")
            }
            if flexible:
                for k in ("bonds", "moving", "limits"):
                    data[k] = torch.as_tensor(f[k], device=device)
                lengths = f["moving"].any(2).sum(1)
            ids = f["ids"]
        n = data["mask"].sum(1).cpu().numpy()
        results = []
        for sub in np.array_split(
            np.argsort(n, kind="stable"), int(np.ceil(len(n) / batch))
        ):
            count = n[sub].max()
            xyz, mask, roles, idx = [
                data[k][sub, :count] for k in ("xyz", "mask", "roles", "idx")
            ]
            initial = rng.normal(size=(len(sub), starts, 7))
            initial[:, :, :3] = (initial[:, :, :3] * 3).clip(-8, 8)
            initial[:, :, 3:] /= np.linalg.norm(
                initial[:, :, 3:], axis=2, keepdims=True
            )
            flex = None
            if flexible:
                rotors = int(lengths[sub].max())
                angles = torsion_rng.normal(size=(len(sub), starts, rotors))
                angles[:, ::2] = 0
                initial = np.concatenate((initial, angles), axis=2)
                flex = dict(
                    bonds=data["bonds"][sub, :rotors],
                    moving=data["moving"][sub, :rotors, :count].float(),
                    limits=data["limits"][sub, :count, :count],
                )
            energy, poses = place(
                grid, xyz, idx, mask, origin.new_tensor(initial), steps=steps, flex=flex
            )
            scores, index = energy.topk(8, largest=False)
            best = poses[torch.arange(len(sub), device=device)[:, None], index]
            contacts = (sample(shell, best, roles, 10.0) * mask[:, None]).sum(-1)
            results.append(
                (
                    sub,
                    scores.cpu().numpy(),
                    contacts.cpu().numpy(),
                    (best[:, 0] + origin).cpu().numpy(),
                )
            )
        x = np.zeros(data["xyz"].shape, dtype=np.float32)
        e = np.empty((len(n), 8), dtype=np.float32)
        c = np.empty_like(e)
        for sub, scores, contacts, best in results:
            e[sub] = scores
            c[sub] = contacts
            x[sub, : best.shape[1]] = best
        if not all(np.isfinite(a).all() for a in (e, c, x)):
            raise ValueError(name)
        np.savez_compressed(
            output / (name + ".npz"), energy=e, contacts=c, best=x, n=n, ids=ids
        )
        print(name, len(n), round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--flexible", action="store_true")
    args = p.parse_args()
    run(args.folder, args.output, args.device, flexible=args.flexible)
    print("complete", flush=True)
