"""Compare box-only docking with receptor-predicted interaction-site sampling."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import gemmi
import numpy as np
from rdkit import Chem
import torch

from benchmarks.pose_ranking.archive import predict
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import ballast, beacon, binnacle, frontier, precision, quay
from docking.refine.choice._site_inputs import Receptor
from synthesize import MODELS, NATIVE, ROOT, placed, write_and_correct


BINARY = Path("build/docking-pose-archive").resolve()
RANKER = Path("benchmarks/weights/pose-pool.fdpose").resolve()


def run(request):
    row, model, ballast_model, output = request
    torch.set_num_threads(1)
    panel, key = row["panel"], row["key"]
    source = ROOT / "allowed" / panel / key
    destination = output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    start = time.perf_counter()
    try:
        receptor, ligand = source / "receptor.cif", source / "ligand.cif"
        center, size = row["center"], row["size"]
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
        elements = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        molecule = Chem.SDMolSupplier(str(source / "poses.sdf"))[0]
        points, predicted_elements = beacon.predict_sites(model, receptor, center, size, elements)
        field_seconds = time.perf_counter() - start
        rec = Receptor.from_cif(receptor)
        details = dict(status=0, field_seconds=field_seconds, markers=len(points))
        with TemporaryDirectory() as tmp:
            field = Path(tmp) / "beacon.txt"
            field.write_text("\n".join(f"{x:.5f} {y:.5f} {z:.5f} {element}" for (x, y, z), element in
                                       zip(points, predicted_elements, strict=True)))
            for mode in ("control", "beacon"):
                begin = time.perf_counter()
                options = dict(site_field=field, site_extra=True, site_strength=1.6) if mode == "beacon" and len(points) else {}
                pool = predict(BINARY, receptor, ligand, center, size, seed=17, ranker=RANKER, threads=1, **options)
                if tuple(pool["ccd_names"]) != names:
                    raise ValueError("Prepared ligand atom order changed")
                ranked = frontier.predict(receptor, ligand, pool, MODELS, NATIVE, wide_rank=True, threads=1)
                write_and_correct(placed(molecule, ranked.xyz[0]), graph, rec, destination, mode)
                chosen = 0
                if ballast_model and len(ranked.xyz) > 1:
                    native = precision.library(NATIVE)
                    atom, edges = binnacle.atom_features(receptor, ligand, names, ranked.xyz, native=native)
                    interactions = precision.physics.encode(receptor, ligand, names, ranked.xyz, native=native).matrix()
                    features = quay.shortlist_features(ranked.xyz, elements, ranked.input_energy, interactions,
                                                       np.asarray(ranked.diagnostics["atom_adjustment"]),
                                                       np.asarray(ranked.diagnostics["displacement_A"]))
                    chosen = ballast.choose(ballast_model, atom, edges, features, site=False)
                write_and_correct(placed(molecule, ranked.xyz[chosen]), graph, rec, destination, mode + "-ballast")
                with Chem.SDWriter(str(destination / f"{mode}-shortlist.sdf")) as writer:
                    for pose in ranked.xyz:
                        writer.write(placed(molecule, pose))
                # Keep the nine-pose archive separate from first-pose evaluation.
                folder = destination / "shortlist"
                folder.mkdir(exist_ok=True)
                (destination / f"{mode}-shortlist.sdf").replace(folder / f"{mode}.sdf")
                details[mode] = dict(seconds=time.perf_counter() - begin, chosen=chosen + 1,
                                     candidates=len(pool["poses_A"]))
        receipt.write_text(json.dumps(details))
        return panel, key, "ok", len(points), details["beacon"]["chosen"]
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ballast", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = json.loads((ROOT / "beacon-boxes.json").read_text())
    rows.sort(key=lambda row: hashlib.sha256(("beacon-eval17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    output = ROOT / "synthesis-beacon"
    output.mkdir(exist_ok=True)
    (output / "roster.json").write_text(json.dumps(rows))
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, [(row, args.model, args.ballast, output) for row in rows], chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
