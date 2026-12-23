"""Combine candidate ranking, shortlist selection and bounded physical refinement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import time

import gemmi
import numpy as np
from rdkit import Chem
import torch

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import ballast, binnacle, fender, frontier, precision, quay, rosette
from docking.refine.choice._site_inputs import Receptor


ROOT = Path("build/frontier")
MODELS = Path("benchmarks/weights/refinement").resolve()
NATIVE = Path("build/libdocking-rigid.dylib").resolve()


def placed(graph, coordinates):
    molecule = Chem.Mol(graph)
    for i, point in enumerate(coordinates):
        molecule.GetConformer().SetAtomPosition(i, point)
    return molecule


def write_and_correct(molecule, reference, receptor, destination, name):
    path = destination / f"{name}.sdf"
    Chem.MolToMolFile(molecule, str(path))
    # The physical step uses the same reported coordinates as the existing
    # first-pose verifier and the standalone refinement experiment.
    molecule = Chem.MolFromMolFile(str(path))
    corrected_path = destination / f"{name}-fender.sdf"
    try:
        _, corrected, details = fender.repair(molecule, reference, receptor)
        if details["rigid"] or details["strain"] or details["second_move"]:
            Chem.MolToMolFile(corrected, str(corrected_path))
        else:
            corrected_path.write_bytes(path.read_bytes())
        return details
    except (ValueError, RuntimeError) as error:
        corrected_path.write_bytes(path.read_bytes())
        return dict(error=repr(error))


def run(request):
    row, models, output = request
    torch.set_num_threads(1)
    panel, key = row["panel"], row["key"]
    root = models.get("root", ROOT)
    native_path = models.get("native", NATIVE)
    source = root / "allowed" / panel / key
    destination = output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    start = time.perf_counter()
    try:
        receptor, ligand = source / "receptor.cif", source / "ligand.cif"
        with np.load(root / "raw-pools" / panel / key / "pool.npz") as data:
            pool = dict(data)
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
        if tuple(pool["ccd_names"]) != names:
            raise ValueError("Archive and prepared ligand atom order differ")
        elements = np.array([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        molecule = Chem.SDMolSupplier(str(source / "poses.sdf"))[0]
        prior, points, marker_elements = None, None, None
        if row["site"]:
            with np.load(source / "marker.npz") as marker:
                points, marker_elements = marker["points"], marker["elements"]
            prior = rosette.Rosette(points, marker_elements)
        ranked = frontier.predict(receptor, ligand, pool, MODELS, native_path, inlay=prior,
                                   elements=elements, quay_model=models["quay"] if prior is not None else None,
                                   draft_model=models["draft"] if prior is not None else None,
                                   shoal_model=models["shoal"] if prior is not None else None,
                                   shoal_threshold=models["shoal_threshold"],
                                   spinnaker_model=models["spinnaker"] if prior is not None else None,
                                   sieve_model=models.get("sieve"),
                                   braid_model=models.get("braid"),
                                   wide_rank=prior is None and models.get("sieve") is None, threads=1)
        ranking_seconds = time.perf_counter() - start
        shortlist = destination / "shortlist"
        shortlist.mkdir(exist_ok=True)
        with Chem.SDWriter(str(shortlist / "poses.sdf")) as writer:
            for pose in ranked.xyz:
                writer.write(placed(molecule, pose))
        (shortlist / "ranking.json").write_text(json.dumps(dict(**ranked.diagnostics,
                                                                 original_energy=ranked.input_energy.tolist())))
        chosen = 0
        error = None
        if len(ranked.xyz) > 1 and models["ballast"] is not None:
            try:
                native = precision.library(native_path)
                atom, edges = binnacle.atom_features(receptor, ligand, names, ranked.xyz, native=native)
                interactions = precision.physics.encode(receptor, ligand, names, ranked.xyz, native=native).matrix()
                atom_delta = np.asarray(ranked.diagnostics["atom_adjustment"])
                movement = np.asarray(ranked.diagnostics["displacement_A"])
                features = quay.shortlist_features(ranked.xyz, elements, ranked.input_energy, interactions,
                                                   atom_delta, movement, points, marker_elements)
                chosen = ballast.choose(models["ballast"], atom, edges, features, site=prior is not None)
            except (ValueError, RuntimeError, KeyError) as exc:
                error = repr(exc)
        selection_seconds = time.perf_counter() - start - ranking_seconds
        rec = Receptor.from_cif(receptor)
        physical_start = time.perf_counter()
        first = write_and_correct(placed(molecule, ranked.xyz[0]), graph, rec, destination, "quay")
        if chosen == 0:
            for suffix in ("", "-fender"):
                (destination / f"ballast{suffix}.sdf").write_bytes((destination / f"quay{suffix}.sdf").read_bytes())
            selected = first
        else:
            selected = write_and_correct(placed(molecule, ranked.xyz[chosen]), graph, rec, destination, "ballast")
        receipt.write_text(json.dumps(dict(status=0, rank=chosen + 1, selection_error=error,
                                          quay_repair=first, ballast_repair=selected,
                                          ranking_seconds=ranking_seconds, selection_seconds=selection_seconds,
                                          refinement_seconds=time.perf_counter() - physical_start,
                                          seconds=time.perf_counter() - start)))
        return panel, key, "ok", chosen + 1
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quay", type=Path, required=True)
    parser.add_argument("--ballast", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--shoal", type=Path)
    parser.add_argument("--spinnaker", type=Path)
    parser.add_argument("--sieve", type=Path, help="Optional full-archive candidate-preservation model")
    parser.add_argument("--braid", type=Path, help="Optional chemical ranker of the frozen Sieve expanded union")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--suffix", default="-expanded")
    args = parser.parse_args()
    rows = json.loads((args.root / "allowed/roster.json").read_text())
    # A fixed ordering provides a diverse, repeatable smoke run and checkpoints.
    rows.sort(key=lambda row: hashlib.sha256(("synthesis-17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    threshold = 0.
    if args.shoal is not None:
        receipt = json.loads(args.shoal.with_suffix(".json").read_text())
        if hashlib.sha256(args.quay.read_bytes()).hexdigest() != receipt["teacher_sha256"]:
            parser.error("Shoal was trained with a different Quay model")
        threshold = receipt["threshold"]
    if args.spinnaker is not None:
        receipt = json.loads(args.spinnaker.with_suffix(".json").read_text())
        if hashlib.sha256(args.quay.read_bytes()).hexdigest() != receipt["teacher_sha256"]:
            parser.error("Spinnaker was trained with a different Quay model")
    if args.sieve is not None and any(model is not None for model in (args.draft, args.shoal, args.spinnaker)):
        parser.error("Sieve is an alternative to Draft, Shoal and Spinnaker candidate selection")
    if args.braid is not None and args.sieve is None:
        parser.error("Braid requires its frozen Sieve model")
    models = dict(quay=args.quay, ballast=args.ballast, draft=args.draft,
                  shoal=args.shoal, shoal_threshold=threshold, spinnaker=args.spinnaker,
                  sieve=args.sieve, braid=args.braid, root=args.root.resolve(), native=args.native.resolve())
    output = args.output or args.root / f"synthesis{args.suffix}"
    output.mkdir(exist_ok=True)
    (output / "roster.json").write_text(json.dumps(rows))
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, [(row, models, output) for row in rows], chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
