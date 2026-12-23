"""Compare native flexible-ligand beam search with the matched search budget."""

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
from docking.refine import ballast, binnacle, frontier, precision, quay, rosette
from docking.refine.choice._site_inputs import Receptor
from synthesize import MODELS, NATIVE, ROOT, placed, write_and_correct


RANKER = Path("benchmarks/weights/pose-pool.fdpose").resolve()


def run(request):
    row, binary, quay_model, ballast_model, output = request
    torch.set_num_threads(1)
    panel, key = row["panel"], row["key"]
    source = ROOT / "allowed" / panel / key
    destination = output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    try:
        receptor, ligand = source / "receptor.cif", source / "ligand.cif"
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
        elements = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        molecule = Chem.SDMolSupplier(str(source / "poses.sdf"))[0]
        prior, points, marker_elements = None, None, None
        if row["site"]:
            with np.load(source / "marker.npz") as data:
                points, marker_elements = data["points"], data["elements"]
            prior = rosette.Rosette(points, marker_elements)
        rec = Receptor.from_cif(receptor)
        details = dict(status=0, rotors=row["rotors"])
        with TemporaryDirectory() as tmp:
            options = {}
            if prior is not None:
                field = Path(tmp) / "marker.txt"
                field.write_text("\n".join(f"{x:.5f} {y:.5f} {z:.5f} {int(element)}" for (x, y, z), element in
                                           zip(points, marker_elements, strict=True)))
                options.update(site_field=field, site_strength=1.6, site_extra=True)
            for mode in ("control", "keel"):
                start = time.perf_counter()
                pool = predict(binary, receptor, ligand, row["center"], row["size"], seed=17, threads=1,
                               ranker=RANKER, timeout=300, fragment_beam=mode == "keel", **options)
                if tuple(pool["ccd_names"]) != names:
                    raise ValueError("Prepared ligand atom order changed")
                ranked = frontier.predict(receptor, ligand, pool, MODELS, NATIVE, elements=elements,
                                          inlay=prior, quay_model=quay_model if prior is not None else None,
                                          wide_rank=prior is None, threads=1)
                for index, xyz in enumerate(ranked.xyz, 1):
                    Chem.MolToMolFile(placed(molecule, xyz), str(destination / f"{mode}-r{index:02d}.sdf"))
                write_and_correct(placed(molecule, ranked.xyz[0]), graph, rec, destination, mode)
                chosen = 0
                if ballast_model is not None and len(ranked.xyz) > 1:
                    native = precision.library(NATIVE)
                    atom, edges = binnacle.atom_features(receptor, ligand, names, ranked.xyz, native=native)
                    mat = precision.physics.encode(receptor, ligand, names, ranked.xyz, native=native).matrix()
                    features = quay.shortlist_features(ranked.xyz, elements, ranked.input_energy, mat,
                                                       np.asarray(ranked.diagnostics["atom_adjustment"]),
                                                       np.asarray(ranked.diagnostics["displacement_A"]), points, marker_elements)
                    chosen = ballast.choose(ballast_model, atom, edges, features, site=prior is not None)
                if chosen == 0:
                    for suffix in ("", "-fender"):
                        (destination / f"{mode}-ballast{suffix}.sdf").write_bytes(
                            (destination / f"{mode}{suffix}.sdf").read_bytes())
                else:
                    write_and_correct(placed(molecule, ranked.xyz[chosen]), graph, rec, destination, mode + "-ballast")
                details[mode] = dict(seconds=time.perf_counter() - start, candidates=len(pool["poses_A"]), chosen=chosen + 1)
        receipt.write_text(json.dumps(details))
        return panel, key, "ok", details["control"]["chosen"], details["keel"]["chosen"]
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--quay", type=Path, required=True)
    parser.add_argument("--ballast", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    rows = json.loads((ROOT / "keel-boxes.json").read_text())
    rows.sort(key=lambda row: hashlib.sha256(("keel17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    output = ROOT / "synthesis-keel"
    output.mkdir(exist_ok=True)
    (output / "roster.json").write_text(json.dumps(rows))
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, [(row, args.binary, args.quay, args.ballast, output) for row in rows], chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
