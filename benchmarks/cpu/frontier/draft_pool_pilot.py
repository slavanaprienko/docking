"""Test learned early filtering with the same stored native candidate archive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time

import gemmi
import numpy as np
from rdkit import Chem

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import frontier, rosette


ROOT = Path("build/frontier")
MODELS = Path("benchmarks/weights/refinement")
NATIVE = Path("build/libdocking-rigid.dylib").resolve()


def run(request):
    row, model, output = request
    panel, key = row["panel"], row["key"]
    source = ROOT / "allowed" / panel / key
    destination = output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    start = time.perf_counter()
    try:
        with np.load(ROOT / "raw-pools" / panel / key / "pool.npz") as data:
            pool = dict(data)
        with np.load(source / "marker.npz") as data:
            prior = rosette.Rosette(data["points"], data["elements"])
        receptor, ligand = source / "receptor.cif", source / "ligand.cif"
        query = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        assert tuple(pool["ccd_names"]) == tuple(atom.GetProp("ccd_name") for atom in query.GetAtoms())
        elements = np.array([atom.GetAtomicNum() for atom in query.GetAtoms()])
        diagnostics = {}
        for variant, ranker in (("draft", None), ("draft-quay", ROOT / "quay-2807.txt")):
            result = frontier.predict(receptor, ligand, pool, MODELS, NATIVE, inlay=prior,
                                      elements=elements, quay_model=ranker, draft_model=model, threads=1)
            molecule = Chem.Mol(query)
            for i, point in enumerate(result.xyz[0]):
                molecule.GetConformer().SetAtomPosition(i, point)
            Chem.MolToMolFile(molecule, str(destination / f"{variant}.sdf"))
            diagnostics[variant] = result.diagnostics["rescored_candidates"]
        receipt.write_text(json.dumps(dict(status=0, candidates=diagnostics,
                                          seconds=time.perf_counter() - start)))
        return panel, key, "ok"
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--suffix", default="-8000")
    args = parser.parse_args()
    rows = json.loads((ROOT / "shape-site-pilot/roster.json").read_text())
    output = ROOT / f"draft-pilot{args.suffix}"
    output.mkdir(exist_ok=True)
    (output / "roster.json").write_text(json.dumps(rows))
    with ProcessPoolExecutor(args.workers) as pool:
        requests = [(row, args.model, output) for row in rows]
        for result in pool.map(run, requests, chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
