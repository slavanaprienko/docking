"""Warm paired timings for search through post-ranking repair of nine poses."""

import sys
import torch
import json
import time
import numpy as np
from pathlib import Path
from benchmarks.run import read_ccd
from fixed_dock.inputs import heavy_graph
from fixed_dock.refine import physics
from fixed_dock.refine.rigid import _native
from fixed_dock.gpu.search import search
from fixed_dock.gpu.ranking import Ranker, tournament, features
from fixed_dock.gpu.conformers import conformers
from fixed_dock.gpu.relax import relax


def run(c, fast, d, r):
    t = time.perf_counter()
    path = d / (c["ligand"] + ".cif")
    m = heavy_graph(read_ccd(path)[0])
    enc = physics.encode(
        d / (c["receptor"] + ".cif"),
        path,
        tuple(a.GetProp("ccd_name") for a in m.GetAtoms()),
        m.GetConformer().GetPositions()[None],
        native=_native.library(),
    )
    shapes = conformers(m, 64, threads=4)
    t1 = time.perf_counter()
    e, x = search(
        m,
        enc,
        c["center"],
        starts=2048,
        shapes=shapes,
        return_all=True,
        capture=fast,
        direct=fast,
    )
    poses = x.cpu().numpy().astype(float)
    t2 = time.perf_counter()
    ix = tournament(r, enc, path, poses, workers=6 if fast else 1)
    s = r.scores(features(enc, path, poses[ix]))
    ids = ix[np.argsort(-s, kind="stable")[:9]]
    t3 = time.perf_counter()
    out = relax(m, enc, poses[ids], device="cuda")
    t4 = time.perf_counter()
    return ids, out, [round(v, 5) for v in (t1 - t, t2 - t1, t3 - t2, t4 - t3, t4 - t)]


if __name__ == "__main__":
    torch.set_num_threads(4)
    d = Path(sys.argv[1])
    cases = [
        (k, v)
        for k, v in sorted(json.loads((d / "cases.json").read_text()).items())
        if v
    ][::19]
    r = Ranker("benchmarks/weights/contest", device="cuda")
    run(cases[0][1], True, d, r)
    for i, (k, v) in enumerate(cases):
        y = {f: run(v, f, d, r) for f in [bool(i % 2), not bool(i % 2)]}
        print(
            k,
            *y[False][2],
            *y[True][2],
            np.array_equal(y[False][0], y[True][0]),
            np.abs(y[False][1] - y[True][1]).max(),
            flush=True,
        )
