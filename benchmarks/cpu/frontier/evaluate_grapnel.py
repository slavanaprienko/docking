"""Test partial site-scaffold anchors on flexible occupied-pocket cross-docks."""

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

from benchmarks.pose_ranking.archive import predict, predict_guided
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import ballast, binnacle, frontier, grapnel, precision, quay, rosette
from docking.refine.choice._site_inputs import Receptor
from synthesize import MODELS, NATIVE, ROOT, placed, write_and_correct


BINARY = Path("build/docking-pose-archive").resolve()
RANKER = Path("benchmarks/weights/pose-pool.fdpose").resolve()


def run(request):
    row, output = request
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
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
        elements = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        molecule = Chem.SDMolSupplier(str(source / "poses.sdf"))[0]
        with np.load(source / "marker.npz") as data:
            points, marker_elements = data["points"], data["elements"]
        mappings = grapnel.mappings(graph, names, points, marker_elements)
        seed_seconds = time.perf_counter() - start
        with TemporaryDirectory() as tmp:
            field = Path(tmp) / "marker.txt"
            field.write_text("\n".join(f"{x:.5f} {y:.5f} {z:.5f} {int(element)}" for (x, y, z), element in
                                       zip(points, marker_elements, strict=True)))
            options = dict(seed=17, ranker=RANKER, timeout=300, site_field=field, site_strength=1.6, site_extra=True)
            args = (BINARY, receptor, ligand, row["center"], row["size"])
            if mappings:
                base, arms = predict_guided(*args, mappings=mappings, arms="release", **options)
                guided = arms["release"]
                guided["baseline_indices"] = base["baseline_indices"]
                guided["site_extra"] = True
                guided["shape_extra"] = True
            else:
                base = predict(*args, threads=1, **options)
                guided = base
        base["site_extra"] = True
        native_seconds = time.perf_counter() - start - seed_seconds
        prior = rosette.Rosette(points, marker_elements)
        rec = Receptor.from_cif(receptor)
        models = (ROOT / "ballast-secondary.pt", ROOT / "ballast-expanded.pt")
        results = dict(status=0, mappings=len(mappings), mapped_atoms=max((len(m[1]) for m in mappings), default=0),
                       seed_seconds=seed_seconds, native_seconds=native_seconds)
        for mode, pool in (("control", base), ("grapnel", guided)):
            begin = time.perf_counter()
            if tuple(pool["ccd_names"]) != names:
                raise ValueError("Prepared ligand atom order changed")
            ranked = frontier.predict(receptor, ligand, pool, MODELS, NATIVE, elements=elements, inlay=prior,
                                      quay_model=ROOT / "quay-2807.txt", threads=1)
            for i, xyz in enumerate(ranked.xyz, 1):
                Chem.MolToMolFile(placed(molecule, xyz), str(destination / f"{mode}-r{i:02d}.sdf"))
            write_and_correct(placed(molecule, ranked.xyz[0]), graph, rec, destination, mode)
            index = 0
            if len(ranked.xyz) > 1:
                native = precision.library(NATIVE)
                atom, edges = binnacle.atom_features(receptor, ligand, names, ranked.xyz, native=native)
                mat = precision.physics.encode(receptor, ligand, names, ranked.xyz, native=native).matrix()
                features = quay.shortlist_features(ranked.xyz, elements, ranked.input_energy, mat,
                                                   np.asarray(ranked.diagnostics["atom_adjustment"]),
                                                   np.asarray(ranked.diagnostics["displacement_A"]), points, marker_elements)
                index = ballast.ensemble_choice([ballast.scores(model, atom, edges, features, site=True) for model in models])
            if index:
                write_and_correct(placed(molecule, ranked.xyz[index]), graph, rec, destination, mode + "-ballast")
            else:
                for suffix in ("", "-fender"):
                    (destination / f"{mode}-ballast{suffix}.sdf").write_bytes(
                        (destination / f"{mode}{suffix}.sdf").read_bytes())
            results[mode] = dict(candidates=len(pool["poses_A"]), chosen=index + 1, seconds=time.perf_counter() - begin)
        receipt.write_text(json.dumps(results))
        return panel, key, "ok", len(mappings), results["mapped_atoms"]
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = [row for row in json.loads((ROOT / "keel-boxes.json").read_text()) if row["site"]]
    rows.sort(key=lambda row: hashlib.sha256(("grapnel17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    output = ROOT / "synthesis-grapnel"
    output.mkdir(exist_ok=True)
    (output / "roster.json").write_text(json.dumps(rows))
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, [(row, output) for row in rows], chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
