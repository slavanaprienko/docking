"""Combine saved H100 search slates and Fixed Dock 0.9 poses in one frame."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import torch
from benchmarks.run import read_ccd
from fixed_dock.inputs import heavy_graph
from fixed_dock.gpu.portfolio import consensus
from fixed_dock.gpu.ranking import Ranker
from fixed_dock.gpu.relax import relax
from fixed_dock.refine import physics
from fixed_dock.refine.rigid import _native


def combine(inputs, case, gpu, cpu, ranker, weights, contrast=None):
    def source(name):
        path = inputs / (case[name] + ".cif")
        if sha256(path.read_bytes()).hexdigest() != case[name]:
            raise ValueError("Mismatched input file")
        return path

    rec, ccd = source("receptor"), source("ligand")
    mol = heavy_graph(read_ccd(ccd)[0])
    names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
    if names != tuple(gpu["names"]) or names != tuple(cpu["ccd_names"]):
        raise ValueError("Inconsistent atom order")
    raw = np.concatenate((gpu["grid"], gpu["broad"]))
    enc = physics.encode(rec, ccd, names, raw, native=_native.library())
    grid, broad = np.split(relax(mol, enc, raw, device="cpu"), [len(gpu["grid"])])
    out = dict(names=names)
    for arm in ("cold", "assisted"):
        if arm == "assisted" and arm + "_adjusted" not in cpu:
            continue
        slates = (broad, grid, cpu[arm + "_adjusted"])
        ids, gains = consensus(
            enc, ccd, ranker, *slates, weights=weights, contrast=contrast
        )
        out[arm] = np.concatenate(slates)[ids[:9]]
        out[arm + "_indices"] = ids[:9]
        out[arm + "_gains"] = gains[:9]
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("inputs", "gpu", "cpu", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--contrast", type=Path, help="Optional experimental LightGBM ranker"
    )
    args = parser.parse_args()
    contrast = None
    if args.contrast:
        import lightgbm

        contrast = lightgbm.Booster(model_file=str(args.contrast))
    torch.set_num_threads(1)
    folder = Path(__file__).resolve().parents[1] / "weights"
    ranker = Ranker(folder / "contest")
    weights = np.load(folder / "shells.npy")
    args.output.mkdir(parents=True, exist_ok=False)
    for key, case in json.loads((args.inputs / "cases.json").read_text()).items():
        if case is None:
            continue
        if not key.replace("-", "").replace("_", "").isalnum():
            raise ValueError("Invalid case name")
        name = key + ".npz"
        with np.load(args.gpu / name) as gpu, np.load(args.cpu / name) as cpu:
            result = combine(args.inputs, case, gpu, cpu, ranker, weights, contrast)
        np.savez_compressed(args.output / name, **result)
        print(key, flush=True)


if __name__ == "__main__":
    main()
