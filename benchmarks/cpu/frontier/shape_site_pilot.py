"""Evaluate independent atom-cloud shape seeding on the matched site protocol."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import hashlib
import json
import time

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.pose_ranking.archive import predict_guided
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import frontier, rosette, shape_seeds
from docking.refine.choice._site_inputs import Receptor


ROOT = Path("build/frontier")
INPUT = ROOT / "allowed"
OUTPUT = ROOT / "shape-site-pilot"
BINARY = Path("build/docking-pose-archive").resolve()
NATIVE = Path("build/libdocking-rigid.dylib").resolve()
MODELS = Path("benchmarks/weights/refinement").resolve()
RANKER = Path("benchmarks/weights/pose-pool.fdpose").resolve()
QUAY = ROOT / "quay-2807.txt"


def run(row):
    panel, key = row["panel"], row["key"]
    source = INPUT / panel / key
    destination = OUTPUT / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    start = time.perf_counter()
    try:
        with np.load(source / "marker.npz") as marker:
            points, elements = marker["points"], marker["elements"]
        receptor, ligand = source / "receptor.cif", source / "ligand.cif"
        query = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        names = tuple(atom.GetProp("ccd_name") for atom in query.GetAtoms())
        z = np.array([atom.GetAtomicNum() for atom in query.GetAtoms()])
        rec = Receptor.from_cif(receptor)
        seeds = shape_seeds.align(query, points, elements, rec.xyz)
        if len(names) < 6 or not seeds:
            receipt.write_text(json.dumps(dict(status=1, reason="No shape seeds")))
            return panel, key, "no_seeds"
        mappings = [(3, [(name, xyz.tolist()) for name, xyz in zip(names, seed)]) for seed in seeds]
        elapsed_seed = time.perf_counter() - start
        low, high = points.min(0), points.max(0)
        with TemporaryDirectory() as tmp:
            field = Path(tmp) / "site.txt"
            field.write_text("\n".join(" ".join(map(str, [*point, int(element)]))
                                       for point, element in zip(points, elements)) + "\n")
            base, arms = predict_guided(BINARY, receptor, ligand, (low + high) / 2,
                                        np.maximum(20, high - low + 8), mappings=mappings,
                                        seed=17, ranker=RANKER, arms="release", site_field=field,
                                        site_strength=1.6, site_extra=True)
        pool = arms["release"]
        pool["baseline_indices"] = base["baseline_indices"]
        pool["site_extra"] = True
        pool["shape_extra"] = True
        if tuple(pool["ccd_names"]) != names:
            raise ValueError("Shape seeds and native ligand atom order differ")
        prior = rosette.Rosette(points, elements)
        variants = {"shape": None, "shape-quay": QUAY} if QUAY.is_file() else {"shape": None}
        for kind, model in variants.items():
            result = frontier.predict(receptor, ligand, pool, MODELS, NATIVE,
                                      inlay=prior, elements=z, quay_model=model, threads=1)
            molecule = Chem.Mol(query)
            for i, point in enumerate(result.xyz[0]):
                molecule.GetConformer().SetAtomPosition(i, point)
            Chem.MolToMolFile(molecule, str(destination / f"{kind}.sdf"))
        receipt.write_text(json.dumps(dict(status=0, seeds=len(seeds), seed_seconds=elapsed_seed,
                                          seconds=time.perf_counter() - start)))
        return panel, key, "ok", len(seeds)
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = [row for row in json.loads((INPUT / "roster.json").read_text()) if row["site"]]
    limits = dict(astex=100, wierbowski=60, tide=33, posex=100)
    rows.sort(key=lambda row: hashlib.sha256(("shape-site-17" + row["panel"] + row["key"]).encode()).digest())
    selected = [row for panel, limit in limits.items() for row in [r for r in rows if r["panel"] == panel][:limit]]
    if args.limit:
        selected = selected[:args.limit]
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "roster.json").write_text(json.dumps(selected))
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, selected, chunksize=2):
            print(*result, flush=True)
    (OUTPUT / "finished").touch()
