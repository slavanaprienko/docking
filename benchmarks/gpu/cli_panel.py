"""Measure both released CUDA CLI settings on the historical blind-input pilot."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from rdkit import Chem
import torch

from benchmarks.run import read_ccd
from fixed_dock.__main__ import main
from fixed_dock.inputs import heavy_graph


def run(folder, case, device, diverse):
    def source(key):
        path = folder / (case[key] + ".cif")
        if hashlib.sha256(path.read_bytes()).hexdigest() != case[key]:
            raise ValueError("Unexpected input hash")
        return path

    rec, lig = source("receptor"), source("ligand")
    mol = heavy_graph(read_ccd(lig)[0])
    names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        previous = sys.argv
        sys.argv = [
            "fixed_dock",
            "--device",
            device,
            "--receptor",
            str(rec),
            "--ligand",
            str(lig),
            "--center",
            *map(str, case["center"]),
            "--out-dir",
            str(out),
        ]
        if diverse:
            sys.argv.append("--diverse-conformers")
        try:
            start = time.perf_counter()
            rc = main()
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            sys.argv = previous
        if rc:
            raise RuntimeError((out / "scores.tsv").read_text())
        with (out / "scores.tsv").open() as stream:
            (row,) = csv.DictReader(stream, delimiter="\t")
        poses = list(Chem.SDMolSupplier(str(out / row["pose_file"])))
        if not 0 < len(poses) == int(row["poses"]) <= 9:
            raise ValueError("Unexpected pose count")
        for i, pose in enumerate(poses, 1):
            if (
                pose is None
                or pose.GetIntProp("rank") != i
                or [a.GetAtomicNum() for a in pose.GetAtoms()]
                != [a.GetAtomicNum() for a in mol.GetAtoms()]
            ):
                raise ValueError("Unexpected pose order or atom identity")
        return (
            names,
            np.stack([p.GetConformer().GetPositions() for p in poses]),
            elapsed,
        )


def panel():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cuda", "torch-cpu"), default="cuda")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    plan = json.loads((args.inputs / "cases.json").read_text())
    for i, (key, case) in enumerate(sorted(plan.items())):
        target = args.output / (key + ".npz")
        if not case or target.exists():
            continue
        result = {}
        for diverse in (i % 2, 1 - i % 2):
            arm = "diverse" if diverse else "default"
            names, poses, elapsed = run(args.inputs, case, args.device, diverse)
            result[arm] = poses
            result[arm + "_seconds"] = elapsed
            print(key, arm, elapsed, flush=True)
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, names=names, **result)
        tmp.replace(target)


if __name__ == "__main__":
    panel()
