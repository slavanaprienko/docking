"""Compare matched search on CUDA, including one-time grid preparation and graph capture."""

from time import perf_counter
from pathlib import Path
import sys
import json
import numpy as np
from benchmarks.run import read_ccd
from fixed_dock.inputs import heavy_graph
from fixed_dock.refine import physics
from fixed_dock.refine.rigid import _native
from fixed_dock.gpu.search import search, PocketGrid
from fixed_dock.gpu.conformers import conformers


def measure(folder, k, c):
    path = folder / (c["ligand"] + ".cif")
    mol = heavy_graph(read_ccd(path)[0])
    xyz = mol.GetConformer().GetPositions()
    enc = physics.encode(
        folder / (c["receptor"] + ".cif"),
        path,
        tuple(a.GetProp("ccd_name") for a in mol.GetAtoms()),
        xyz[None],
        native=_native.library(),
    )
    shapes = conformers(mol, 64, threads=4)
    cache = PocketGrid()

    def call(mode):
        t = perf_counter()
        e, x = search(
            mol,
            enc,
            c["center"],
            starts=2048,
            shapes=shapes,
            return_all=True,
            direct=mode in ("direct", "both", "cached"),
            capture=mode in ("graph", "both", "cached"),
            cache=cache if mode == "cached" else None,
        )
        values = e.cpu().numpy(), x.cpu().numpy()
        return perf_counter() - t, values

    _, ref = call("cached")
    _, ref = call("base")
    modes = ("base", "direct", "graph", "both", "cached")
    for i in range(3):
        for mode in modes[:: 1 if i % 2 == 0 else -1]:
            elapsed, result = call(mode)
            print(
                k,
                len(xyz),
                i,
                mode,
                round(elapsed, 6),
                *(float(np.abs(a - b).max()) for a, b in zip(ref, result)),
                flush=True,
            )


if __name__ == "__main__":
    f = Path(sys.argv[1])
    cases = [
        (k, v)
        for k, v in sorted(json.loads((f / "cases.json").read_text()).items())
        if v
    ]
    for k, v in cases[::19]:
        measure(f, k, v)
