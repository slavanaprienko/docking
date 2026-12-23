"""Compare template-conditioned alternate conformers at the ordinary native budget."""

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
from benchmarks.cpu.frontier.synthesize import MODELS, NATIVE, ROOT, placed, write_and_correct
from docking.inputs import heavy_graph
from docking.refine import ballast, binnacle, frontier, precision, quay, rosette, weft
from docking.refine.choice._site_inputs import Receptor


RANKER = Path("benchmarks/weights/pose-pool.fdpose").resolve()


def rank_arm(mode, pool, receptor, ligand, graph, molecule, names, elements,
             points, marker_elements, prior, rec, model_paths, native_path, destination):
    start = time.perf_counter()
    if tuple(pool["ccd_names"]) != names:
        raise ValueError("Prepared ligand atom order changed")
    ranked = frontier.predict(receptor, ligand, pool, MODELS, native_path, elements=elements,
                              inlay=prior, quay_model=model_paths[0], threads=1)
    ranking_seconds = time.perf_counter() - start
    for i, xyz in enumerate(ranked.xyz, 1):
        Chem.MolToMolFile(placed(molecule, xyz), str(destination / f"{mode}-r{i:02d}.sdf"))

    selection_start = time.perf_counter()
    index = 0
    if len(ranked.xyz) > 1:
        native = precision.library(native_path)
        atom, edges = binnacle.atom_features(receptor, ligand, names, ranked.xyz, native=native)
        mat = precision.physics.encode(receptor, ligand, names, ranked.xyz, native=native).matrix()
        features = quay.shortlist_features(ranked.xyz, elements, ranked.input_energy, mat,
                                           np.asarray(ranked.diagnostics["atom_adjustment"]),
                                           np.asarray(ranked.diagnostics["displacement_A"]), points, marker_elements)
        index = ballast.ensemble_choice([ballast.scores(model, atom, edges, features, site=True)
                                        for model in model_paths[1:]])
    selection_seconds = time.perf_counter() - selection_start

    physical_start = time.perf_counter()
    first = write_and_correct(placed(molecule, ranked.xyz[0]), graph, rec, destination, mode)
    if index:
        selected = write_and_correct(placed(molecule, ranked.xyz[index]), graph, rec, destination, mode + "-ballast")
    else:
        for suffix in ("", "-fender"):
            (destination / f"{mode}-ballast{suffix}.sdf").write_bytes((destination / f"{mode}{suffix}.sdf").read_bytes())
        selected = first
    return dict(candidates=len(pool["poses_A"]), raw_poses=len(ranked.xyz), chosen=index + 1,
                ranking_seconds=ranking_seconds, selection_seconds=selection_seconds,
                refinement_seconds=time.perf_counter() - physical_start,
                quay_repair=first, ballast_repair=selected)


def run(request):
    row, binary, model_paths, native_path, output, single = request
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
        if molecule is None or molecule.GetNumAtoms() != len(names):
            raise ValueError("Prepared pose molecule and query CCD differ")
        with np.load(source / "marker.npz") as data:
            points, marker_elements = data["points"], data["elements"]
        prior = rosette.Rosette(points, marker_elements)
        rec = Receptor.from_cif(receptor)
        results = dict(status=0, rotors=row.get("rotors"))
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            field = directory / "marker.txt"
            field.write_text("\n".join(f"{x:.5f} {y:.5f} {z:.5f} {int(element)}" for (x, y, z), element in
                                       zip(points, marker_elements, strict=True)))
            options = dict(seed=17, threads=1, ranker=RANKER, timeout=300,
                           site_field=field, site_strength=1.6, site_extra=True)
            for mode in (("weft",) if single else ("control", "weft")):
                start = time.perf_counter()
                search_ligand = ligand
                if mode == "weft":
                    search_ligand = directory / "conditioned.cif"
                    generation = weft.add_conformers(ligand, search_ligand, points, marker_elements, seed=17)
                    generation_seconds = time.perf_counter() - start
                    results["weft_generation"] = dict(generation, seconds=generation_seconds,
                                                       conformers=len(generation["selected"]))
                native_start = time.perf_counter()
                pool = predict(binary, receptor, search_ligand, row["center"], row["size"], **options)
                native_seconds = time.perf_counter() - native_start
                # Keep identical query chemistry for both learned rankers.
                arm = rank_arm(mode, pool, receptor, ligand, graph, molecule, names, elements,
                               points, marker_elements, prior, rec, model_paths, native_path, destination)
                results[mode] = dict(arm, native_seconds=native_seconds, seconds=time.perf_counter() - start)
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(results))
        temporary.replace(receipt)
        return panel, key, "ok", results["weft_generation"]["conformers"], results["weft"]["chosen"]
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--quay", type=Path, default=ROOT / "quay-2807.txt")
    parser.add_argument("--ballast", type=Path, default=ROOT / "ballast-secondary.pt")
    parser.add_argument("--other-ballast", type=Path, default=ROOT / "ballast-expanded.pt")
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--roster", type=Path, default=ROOT / "keel-boxes.json")
    parser.add_argument("--output", type=Path, default=ROOT / "synthesis-weft")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--single", action="store_true", help="Evaluate only Weft against an existing matched control")
    args = parser.parse_args()
    rows = [row for row in json.loads(args.roster.read_text()) if row["site"]]
    rows.sort(key=lambda row: hashlib.sha256(("weft17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(binary=hashlib.sha256(args.binary.read_bytes()).hexdigest(), single=args.single,
                  models={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in (args.quay, args.ballast, args.other_ballast, args.native)})
    config_path = args.output / "configuration.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        parser.error("This output already belongs to a different Weft configuration")
    config_path.write_text(json.dumps(config, indent=2))
    (args.output / "roster.json").write_text(json.dumps(rows))
    paths = (args.quay, args.ballast, args.other_ballast)
    requests = [(row, args.binary, paths, args.native, args.output, args.single) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, requests, chunksize=2):
            print(*result, flush=True)
    (args.output / "finished").touch()


if __name__ == "__main__":
    main()
