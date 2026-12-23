"""Apply the same bounded physical correction to every stored first pose."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time

import gemmi
from rdkit import Chem

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import fender
from docking.refine.choice._site_inputs import Receptor


ROOT = Path("build/frontier")
OUTPUT = ROOT / "fender-pilot"


def run(row):
    panel, key = row["panel"], row["key"]
    source = ROOT / "allowed" / panel / key
    prediction = ROOT / "fender-inputs" / panel / key / "pose.sdf"
    destination = OUTPUT / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    start = time.perf_counter()
    try:
        molecule = Chem.MolFromMolFile(str(prediction))
        reference = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(source / "ligand.cif")).sole_block())[0])
        receptor = Receptor.from_cif(source / "receptor.cif")
        if molecule is None or molecule.GetNumAtoms() != reference.GetNumAtoms():
            raise ValueError("Malformed saved ligand")
        xyz, moved = fender.rigid_repair(molecule, receptor)
        rigid = fender.with_coordinates(molecule, xyz)
        adjusted, strain = fender.strain_repair(rigid, reference, receptor)
        if strain:
            xyz, second_move = fender.rigid_repair(adjusted, receptor)
            adjusted = fender.with_coordinates(adjusted, xyz)
        else:
            second_move = False
        # Preserve exact saved coordinates when the physical model finds no issue.
        if moved:
            Chem.MolToMolFile(rigid, str(destination / "fender-rigid.sdf"))
        else:
            (destination / "fender-rigid.sdf").write_bytes(prediction.read_bytes())
        if strain or second_move:
            Chem.MolToMolFile(adjusted, str(destination / "fender.sdf"))
        else:
            (destination / "fender.sdf").write_bytes((destination / "fender-rigid.sdf").read_bytes())
        receipt.write_text(json.dumps(dict(status=0, rigid=moved, strain=strain,
                                          second_move=second_move, seconds=time.perf_counter() - start)))
        return panel, key, "ok", moved, strain
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = json.loads((ROOT / "fender-inputs/roster.json").read_text())
    if args.limit:
        rows = rows[:args.limit]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, rows, chunksize=2):
            print(*result, flush=True)
    (OUTPUT / "finished").touch()
