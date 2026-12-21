"""Run paired searches on prepared pilot inputs, retaining all trajectories."""

from pathlib import Path
import hashlib
import json
import time
import torch
import numpy as np
from argparse import ArgumentParser
from benchmarks.run import read_ccd
from fixed_dock.inputs import heavy_graph
from fixed_dock.refine import physics
from fixed_dock.refine.rigid import _native
from fixed_dock.gpu.search import search
from fixed_dock.gpu.conformers import conformers
from fixed_dock.gpu.ranking import Ranker, features, diverse
from fixed_dock.gpu.relax import relax


def run(k, c, d, o, weights, ranker, device):
    rec, ccd = [d / (c[t] + ".cif") for t in ("receptor", "ligand")]
    for f in (rec, ccd):
        if hashlib.sha256(f.read_bytes()).hexdigest() != f.stem:
            raise ValueError("Invalid input digest")
    mol = heavy_graph(read_ccd(ccd)[0])
    names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
    xyz = mol.GetConformer().GetPositions()
    enc = physics.encode(
        rec,
        ccd,
        names,
        (xyz - xyz.mean(0) + c["center"])[None],
        native=_native.library(),
    )
    bank = conformers(mol, 16, threads=1)
    data = dict(names=names)
    for arm in (
        ["base", "field"]
        if hashlib.sha256(k.encode()).digest()[0] % 2
        else ["field", "base"]
    ):
        t = time.perf_counter()
        _, x = search(
            mol,
            enc,
            c["center"],
            device=device,
            starts=256,
            steps=60,
            seed=17,
            shapes=bank,
            return_all=True,
            direct=True,
            shell_weights=weights if arm == "field" else None,
        )
        poses = x.cpu().numpy().astype(float)
        data[arm + "_seconds"] = time.perf_counter() - t
        if len(poses) != 256 or not np.isfinite(poses).all():
            raise ValueError("Invalid search pool")
        ids = diverse(poses, range(len(poses)), 24)
        s = ranker.scores(features(enc, ccd, poses[ids]))
        take = ids[np.argsort(-s, kind="stable")[:9]]
        data[arm] = relax(mol, enc, poses[take], device=device)
        data[arm + "_all"] = poses
        data[arm + "_ids"] = take
        data[arm + "_short"] = ids
    tmp = o / (k + ".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(o / (k + ".npz"))
    return k


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    args.outputs.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    folder = Path(__file__).resolve().parents[1] / "weights"
    weights = np.load(folder / "shells.npy")
    ranker = Ranker(folder / "contest", device=args.device)
    for k, c in json.loads((args.inputs / "cases.json").read_text()).items():
        if c:
            if not k.replace("-", "").replace("_", "").isalnum():
                raise ValueError("Invalid ID")
            print(
                run(k, c, args.inputs, args.outputs, weights, ranker, args.device),
                flush=True,
            )
