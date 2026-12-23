"""Cross the two Quay and Ballast checkpoints on identical saved shortlists."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import gemmi
import numpy as np
from rdkit import Chem
import torch

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import ballast, binnacle, precision, quay
from docking.refine.choice._site_inputs import Receptor
from synthesize import NATIVE, ROOT, placed, write_and_correct


def run(request):
    row, sources, models, output = request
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
        marker, marker_elements = None, None
        if row["site"]:
            with np.load(source / "marker.npz") as data:
                marker, marker_elements = data["points"], data["elements"]
        native = precision.library(NATIVE)
        rec = Receptor.from_cif(receptor)
        results = {}
        saved = {}
        for label, origin in sources.items():
            shortlist = origin / panel / key / "shortlist"
            ranking = json.loads((shortlist / "ranking.json").read_text())
            payload = (shortlist / "poses.sdf").read_bytes()
            signature = hashlib.sha256(payload + (shortlist / "ranking.json").read_bytes()).digest()
            if signature in saved:
                old_label = saved[signature]
                for name in models.keys() | {"ensemble"}:
                    for suffix in ("", "-fender"):
                        (destination / f"{label}-{name}{suffix}.sdf").write_bytes(
                            (destination / f"{old_label}-{name}{suffix}.sdf").read_bytes())
                results[label] = results[old_label]
                continue
            molecules = []
            for molecule in Chem.SDMolSupplier(str(shortlist / "poses.sdf")):
                match = molecule.GetSubstructMatch(graph, useChirality=True)
                if len(match) != len(names) or molecule.GetNumAtoms() != len(names):
                    raise ValueError("Saved pose changed the query ligand graph")
                molecules.append(Chem.RenumberAtoms(molecule, list(match)))
            xyz = np.stack([mol.GetConformer().GetPositions() for mol in molecules])
            atom, edges = binnacle.atom_features(receptor, ligand, names, xyz, native=native)
            physical = precision.physics.encode(receptor, ligand, names, xyz, native=native).matrix()
            features = quay.shortlist_features(xyz, elements, np.asarray(ranking["original_energy"]), physical,
                                               np.asarray(ranking["atom_adjustment"]), np.asarray(ranking["displacement_A"]),
                                               marker, marker_elements)
            rankings = {}
            chosen = {}
            for name, model in models.items():
                scores, penalty, threshold = ballast.scores(model, atom, edges, features, site=row["site"])
                adjusted = scores - penalty * np.log1p(np.arange(len(scores)))
                best = int(np.argmax(adjusted))
                chosen[name] = best if adjusted[best] - adjusted[0] >= threshold else 0
                rankings[name] = (scores, penalty, threshold)
            chosen["ensemble"] = ballast.ensemble_choice(rankings.values())
            written = {}
            for method, index in chosen.items():
                name = f"{label}-{method}"
                if index in written:
                    for suffix in ("", "-fender"):
                        (destination / f"{name}{suffix}.sdf").write_bytes(
                            (destination / f"{written[index]}{suffix}.sdf").read_bytes())
                else:
                    write_and_correct(placed(molecules[index], xyz[index]), graph, rec, destination, name)
                    written[index] = name
            results[label] = {name: index + 1 for name, index in chosen.items()}
            saved[signature] = label
        receipt.write_text(json.dumps(dict(status=0, ranks=results, seconds=time.perf_counter() - start)))
        return panel, key, "ok", results
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--suffix", default="recombined")
    args = parser.parse_args()
    rows = json.loads((ROOT / "allowed/roster.json").read_text())
    rows.sort(key=lambda row: hashlib.sha256(("recombine17" + row["panel"] + row["key"]).encode()).digest())
    output = ROOT / ("synthesis-" + args.suffix)
    output.mkdir(exist_ok=True)
    (output / "roster.json").write_text(json.dumps(rows))
    sources = (dict(spinnaker=args.source) if args.source is not None else
               dict(initial=ROOT / "synthesis-secondary", expanded=ROOT / "synthesis-expanded"))
    models = dict(secondary=ROOT / "ballast-secondary.pt", full=ROOT / "ballast-expanded.pt")
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, [(row, sources, models, output) for row in rows], chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
