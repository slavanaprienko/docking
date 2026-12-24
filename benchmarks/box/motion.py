"""On external queries, keep the scoring choice fixed and vary the allowed motions."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import gemmi
import numpy as np

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import tern, helm, shearwater as S, precision as P
from docking.refine.rigid._map import _controlled
from docking.refine.rigid._models import load
from docking.refine.rigid._twist import project
from .generate import LIBRARY, WEIGHTS
from .graph_data import matched_errors, symmetries
from .lanyard import inputs


def errors(x, reference, symmetries):
    residual = matched_errors(x, reference, symmetries)
    return np.sqrt(np.square(residual).mean(1))


def measure(case, *, root, movement, steering):
    key, quality = case
    q, d = key.split("__")
    ligand = root / "ligands" / (q + ".cif")
    rec = root / "corpus" / d / "receptor.cif"
    mol = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
    names = tuple(a.GetProp("ccd_name") for a in mol.GetAtoms())
    with np.load(root / "decoys/valid" / (key + ".npz")) as data:
        if key != str(data["pair"]):
            raise ValueError("Mismatched query")
        x = data["xyz"][:24].astype(float)
        reference = data["reference"]
        if movement or steering:
            center, atom = data["box"][0], data["atom"][:24]
        if steering:
            features = data["features"][:24]
            edges = data["edges"]
            proposal = np.mean(
                [
                    tern.predict(tern.load(path, checksum), atom, edges, features, x, explain=True)[2]
                    for path, checksum in steering
                ],
                axis=0,
            )
    native = P.library(LIBRARY)
    models = load(WEIGHTS / "refinement" / "rigid")
    receptor, rows, gaps, force, local, vectors = S.directions(native, rec, ligand, names, x, models)
    original, _ = _controlled(native, receptor, rows, x, project(x, force), gaps)
    structure = S.joints(mol)
    joint = S.frame(x, structure)
    shifts = S.drift(x, quality)
    output = {"raw": x, "rigid": original}
    if movement:
        scalar, vec = helm.features(x, force, local, vectors, atom, center)
        learned = np.mean(
            [helm.predict(helm.load(path, checksum), scalar, vec, force) for path, checksum in movement],
            axis=0,
        )
        corrections = [
            ("learned", learned, 5.0),
            ("blend", 0.5 * (force + learned), 5.0),
            ("more", 1.3 * learned, 5.0),
            ("posterior", learned + 0.65 * shifts, 5.0),
            ("rigid_only", learned, 1.0e6),
        ]
    else:
        corrections = [
            ("flex", force, 6.0),
            ("loose", force, 1.0),
            ("strong", 1.5 * force, 4.0),
            ("posterior", force + 0.8 * shifts, 4.0),
            ("short", 0.6 * force, 6.0),
        ]
    if steering:
        corrections.extend(
            [
                ("steer", proposal, 4.0),
                ("team", proposal + force, 4.0),
                ("trust", 0.65 * proposal + force, 4.0),
                ("dual", proposal + 0.45 * shifts + force, 4.0),
            ]
        )
        if movement:
            corrections.extend([("joint", learned + proposal, 5.0), ("half", learned + 0.5 * proposal, 5.0)])
    for label, field, stiffness in corrections:
        beta = S.solve(joint, field, stiffness=stiffness)
        output[label], _ = S.safe_move(native, receptor, rows, x, structure, gaps, beta)
    permutations = symmetries(root / "corpus", q)
    return {name: errors(poses, reference, permutations) for name, poses in output.items()}


def run(args):
    base, _, x = inputs(args.file, args.model)
    quality = 0.5 * x[..., 0] + 0.5 * x[..., 1:-1].mean(-1) - 0.15 * x[..., -1]
    n = len(quality)
    start = monotonic()
    collected = []
    movement = [(f, sha256(f.read_bytes()).hexdigest()) for f in args.helm]
    steering = [(f, sha256(f.read_bytes()).hexdigest()) for f in args.tern]
    fn = partial(measure, root=args.root, movement=movement, steering=steering)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(fn, zip(base["pair"], quality), chunksize=3), 1):
            collected.append(r)
            if i in (3, n) or i % 200 == 0:
                print(i, round(monotonic() - start, 2), flush=True)
    results = {k: np.stack([r[k] for r in collected]) for k in collected[0]}
    if not np.allclose(results["rigid"], base["adjusted"], atol=2.0e-4):
        raise ValueError("Baseline motion did not replay")
    rows = np.arange(n)
    winner = quality.argmax(1)
    before = results["rigid"][rows, winner]
    near = before < 3.0
    metrics = {}
    for name, y in results.items():
        v = y[rows, winner]
        metrics[name] = dict(
            release=int((y[rows, base["chosen"]] <= 2.0).sum()),
            combined=int((v <= 2.0).sum()),
            within1=int((v <= 1.0).sum()),
            gains=int(((before > 2.0) & (v <= 2.0)).sum()),
            losses=int(((before <= 2.0) & (v > 2.0)).sum()),
            mean_change_A=float((v[near] - before[near]).mean()),
            available=int((y.min(1) <= 2.0).sum()),
        )
        print(name, metrics[name])
    np.savez_compressed(args.output, pair=base["pair"], family=base["family"], choices=winner, **results)
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("file", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", action="append", type=Path, required=True)
    p.add_argument("--helm", type=Path, action="append", default=[])
    p.add_argument("--tern", type=Path, action="append", default=[])
    p.add_argument("--workers", type=int, default=3)
    run(p.parse_args())
