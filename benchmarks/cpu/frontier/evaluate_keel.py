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
from docking.refine import ballast, binnacle, frontier, precision, quay, rosette, tessera
from docking.refine.choice._site_inputs import Receptor
from synthesize import MODELS, NATIVE, ROOT, placed, write_and_correct


RANKER = Path("benchmarks/weights/pose-pool.fdpose").resolve()


def run(request, *, modes=None, spinnaker_model=None):
    row, binary, quay_model, ballast_model, output, variant, variant_options, save_ranks, other_ballast, pair_scoring, control_options = request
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
        details = dict(status=0)
        if "rotors" in row:
            details["rotors"] = row["rotors"]
        with TemporaryDirectory() as tmp:
            options = {}
            if prior is not None:
                field = Path(tmp) / "marker.txt"
                field.write_text("\n".join(f"{x:.5f} {y:.5f} {z:.5f} {int(element)}" for (x, y, z), element in
                                           zip(points, marker_elements, strict=True)))
                options.update(site_field=field, site_strength=1.6, site_extra=True)
            if modes is None:
                modes = ("control", variant) if variant else ("control",)
            for mode in modes:
                start = time.perf_counter()
                search_options = options | (variant_options if mode == variant else control_options)
                pool = predict(binary, receptor, ligand, row["center"], row["size"], seed=17, threads=1,
                               ranker=RANKER, timeout=300, **search_options)
                if tuple(pool["ccd_names"]) != names:
                    raise ValueError("Prepared ligand atom order changed")
                ranked = frontier.predict(receptor, ligand, pool, MODELS, NATIVE, elements=elements,
                                          inlay=prior, quay_model=quay_model if prior is not None else None,
                                          spinnaker_model=spinnaker_model if prior is not None else None,
                                          wide_rank=prior is None, threads=1)
                if save_ranks:
                    for index, xyz in enumerate(ranked.xyz, 1):
                        Chem.MolToMolFile(placed(molecule, xyz), str(destination / f"{mode}-r{index:02d}.sdf"))
                else:
                    shortlist = destination / "shortlist"
                    shortlist.mkdir(exist_ok=True)
                    with Chem.SDWriter(str(shortlist / f"{mode}.sdf")) as writer:
                        for xyz in ranked.xyz:
                            writer.write(placed(molecule, xyz))
                write_and_correct(placed(molecule, ranked.xyz[0]), graph, rec, destination, mode)
                chosen = 0
                rankings = []
                if ballast_model is not None and len(ranked.xyz) > 1:
                    native = precision.library(NATIVE)
                    atom, edges = binnacle.atom_features(receptor, ligand, names, ranked.xyz, native=native)
                    mat = precision.physics.encode(receptor, ligand, names, ranked.xyz, native=native).matrix()
                    features = quay.shortlist_features(ranked.xyz, elements, ranked.input_energy, mat,
                                                       np.asarray(ranked.diagnostics["atom_adjustment"]),
                                                       np.asarray(ranked.diagnostics["displacement_A"]), points, marker_elements)
                    models = (ballast_model,) if other_ballast is None else (ballast_model, other_ballast)
                    rankings = [ballast.scores(model, atom, edges, features, site=prior is not None) for model in models]
                    if other_ballast is None:
                        scores, penalty, threshold = rankings[0]
                        adjusted = scores - penalty * np.log1p(np.arange(len(scores)))
                        best = int(np.argmax(adjusted))
                        chosen = best if adjusted[best] - adjusted[0] >= threshold else 0
                    else:
                        chosen = ballast.ensemble_choice(rankings)
                selections = {"ballast": chosen}
                scorer = pair_scoring.get(mode) if isinstance(pair_scoring, dict) else pair_scoring
                if scorer is not None:
                    model, feature_binary, strength = scorer
                    field_scores = -tessera.energy(model, feature_binary, receptor, ligand, ranked.xyz,
                                                  ranked.input_energy, strength)
                    selections["fieldscore"] = int(np.argmax(field_scores))
                    selections["mixed"] = ballast.ensemble_choice([*rankings, (field_scores, 0., 0.)])
                written = {0: mode}
                for method, index in selections.items():
                    name = mode + "-" + method
                    if index in written:
                        for suffix in ("", "-fender"):
                            (destination / f"{name}{suffix}.sdf").write_bytes(
                                (destination / f"{written[index]}{suffix}.sdf").read_bytes())
                    else:
                        write_and_correct(placed(molecule, ranked.xyz[index]), graph, rec, destination, name)
                        written[index] = name
                details[mode] = dict(seconds=time.perf_counter() - start, candidates=len(pool["poses_A"]), chosen=chosen + 1)
                details[mode]["selections"] = {method: index + 1 for method, index in selections.items()}
        receipt.write_text(json.dumps(details))
        return panel, key, "ok", details.get("control", {}).get("chosen"), details.get(variant, {}).get("chosen")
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
        requests = [(row, args.binary, args.quay, args.ballast, output, "keel", {"fragment_beam": True}, True, None, None, {})
                    for row in rows]
        for result in pool.map(run, requests, chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
