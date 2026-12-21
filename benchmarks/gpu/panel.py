"""Run paired search filters from a content-addressed directory of blind inputs."""

import json
import time
import hashlib
import traceback
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch
from benchmarks.run import read_ccd
from fixed_dock.inputs import heavy_graph
from fixed_dock.refine import physics
from fixed_dock.refine.rigid import _native
from fixed_dock.gpu.ranking import Ranker, features, tournament
from fixed_dock.gpu.search import search
from fixed_dock.gpu.conformers import conformers


def top(x, keep):
    selected = []
    for i, p in enumerate(x):
        if selected and np.any(np.square(x[selected] - p).sum(-1).mean(-1) < 1):
            continue
        selected.append(i)
        if len(selected) == keep:
            break
    return np.array(selected)


def predict(folder, case, ranker, device):
    start = time.perf_counter()

    def source(k):
        f = folder / (case[k] + ".cif")
        if hashlib.sha256(f.read_bytes()).hexdigest() != case[k]:
            raise ValueError("Bad input digest")
        return f

    ccd = source("ligand")
    mol = heavy_graph(read_ccd(ccd)[0])
    xyz = mol.GetConformer().GetPositions()
    names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
    center = case["center"]
    enc = physics.encode(
        source("receptor"),
        ccd,
        names,
        (xyz - xyz.mean(0) + center)[None],
        native=_native.library(),
    )
    bank = conformers(mol, 64, threads=4)
    prepared = time.perf_counter()
    e, x = search(
        mol, enc, center, device=device, starts=2048, shapes=bank, return_all=True
    )
    poses = x.cpu().numpy().astype(float)
    if not len(poses):
        raise ValueError("No finite poses")
    searched = time.perf_counter()
    out = dict(
        names=names,
        n_shapes=len(bank),
        n_poses=len(poses),
        prep=prepared - start,
        search=searched - prepared,
    )
    for arm in ["grid", "broad"]:
        t = time.perf_counter()
        ids = top(poses, 24) if arm == "grid" else tournament(ranker, enc, ccd, poses)
        s = ranker.scores(features(enc, ccd, poses[ids]))
        take = ids[np.argsort(-s, kind="stable")[:9]]
        out[arm] = poses[take]
        out[arm + "_indices"] = take
        out[arm + "_seconds"] = time.perf_counter() - t
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    ranker = Ranker(
        Path(__file__).resolve().parents[1] / "weights/contest", device=args.device
    )
    args.outputs.mkdir(exist_ok=True)
    for token, case in json.loads((args.inputs / "cases.json").read_text()).items():
        if not token.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid ID")
        f = args.outputs / (token + ".npz")
        if case is None or f.exists():
            continue
        try:
            result = predict(args.inputs, case, ranker, args.device)
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **result)
            tmp.replace(f)
            print(
                token,
                result["n_shapes"],
                *[
                    round(result[k], 3)
                    for k in ("prep", "search", "grid_seconds", "broad_seconds")
                ],
                flush=True,
            )
        except Exception:
            print(token, "FAILED", flush=True)
            traceback.print_exc()
