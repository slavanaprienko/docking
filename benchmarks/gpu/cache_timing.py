"""Measure a second ligand on a shared pocket using the pilot input directory."""

from benchmarks.run import read_ccd
from fixed_dock.refine import physics
from fixed_dock.inputs import heavy_graph
from fixed_dock.gpu.ranking import Ranker
from fixed_dock.gpu.conformers import conformers
from fixed_dock.gpu.dock import dock
from time import perf_counter
import numpy as np
import torch
import sys
from fixed_dock.refine.rigid import _native
from fixed_dock.gpu.search import PocketGrid
from pathlib import Path
from collections import defaultdict
import json


def main():
    torch.set_num_threads(4)
    D = Path(sys.argv[1])
    groups = defaultdict(list)
    for k, v in json.load(open(D / "cases.json")).items():
        if v:
            groups[v["receptor"]].append((k, v))
    pair = next(
        z
        for z in groups.values()
        if [k for k, _ in z] == ["cross-7PRM_A1IG3", "self-7PRM_81I"]
    )
    center = pair[0][1]["center"]
    ranker = Ranker("benchmarks/weights/contest")
    cache = PocketGrid()

    def run(k, v, fast=False):
        start = perf_counter()
        ccd = D / (v["ligand"] + ".cif")
        mol = heavy_graph(read_ccd(ccd)[0])
        xyz = mol.GetConformer().GetPositions()
        enc = physics.encode(
            D / (v["receptor"] + ".cif"),
            ccd,
            tuple(a.GetProp("ccd_name") for a in mol.GetAtoms()),
            xyz[None],
            native=_native.library(),
        )
        shapes = conformers(mol, 64, threads=4)
        a = perf_counter()
        result = dock(
            mol,
            enc,
            ccd,
            center,
            ranker,
            device="cpu",
            shapes=shapes,
            broad=True,
            repair=True,
            cache=cache if fast else None,
            workers=4 if fast else 1,
        )
        print(
            k, fast, round(perf_counter() - start, 3), round(a - start, 3), flush=True
        )
        return result

    run(*pair[0], True)
    for rep in range(3):
        r1, r2 = [
            run(*pair[1], flag)
            for flag in ([False, True] if rep % 2 == 0 else [True, False])
        ]
        for field in ("energy", "poses", "order", "scores"):
            np.testing.assert_array_equal(getattr(r1, field), getattr(r2, field))


if __name__ == "__main__":
    main()
