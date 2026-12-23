"""Rerank frozen native shortlists with a joint atom-prototype checkpoint."""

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
from docking.refine import ballast, precision, rigging
from docking.refine.choice._site_inputs import Receptor
from evaluate_flotilla import read_arms, read_shortlists, read_unions
from synthesize import ROOT, NATIVE, placed, write_and_correct


def metadata(root, filename, panel, key, count):
    shortlist = root / panel / key / "shortlist"
    path = shortlist / ("ranking.json" if filename == "poses" else f"{filename}-ranking.json")
    if not path.is_file() and filename != "poses":
        path = shortlist / f"{filename}.json"
    if not path.is_file():
        raise ValueError(f"Missing exact ranking metadata for {shortlist / (filename + '.sdf')}; use --metadata-free explicitly")
    saved = json.loads(path.read_text())
    result = tuple(np.asarray(saved[key], dtype=np.float32)
                   for key in ("original_energy", "atom_adjustment", "displacement_A"))
    if any(value.shape != (count,) or not np.isfinite(value).all() for value in result):
        raise ValueError(f"Ranking metadata and shortlist differ at {path}")
    return result


def choose(model, receptor, ligand, names, xyz, elements, native, marker, marker_elements,
           saved, *, metadata_free, ballast_models=()):
    energy, adjustment, displacement = (None, None, None) if metadata_free else saved
    atom, edges, box, geometry, context = rigging.coordinate_contexts(receptor, ligand, names, xyz, elements,
                                                                    energy, adjustment, displacement, native=native,
                                                                    marker=marker, marker_elements=marker_elements)
    score, penalty, threshold = rigging.scores(model, atom, edges, box, geometry,
                                              metadata_available=not metadata_free)
    adjusted = score - penalty * np.log1p(np.arange(len(score)))
    if metadata_free:
        # Any exact score tie is settled by geometry, independently of search arm order.
        candidates = np.flatnonzero(adjusted == adjusted.max())
        top = int(min(candidates, key=lambda i: xyz[i].tobytes()))
    else:
        top = int(adjusted.argmax())
        if adjusted[top] - adjusted[0] < threshold:
            top = 0
    ensembles = {}
    if ballast_models:
        rankings = [ballast.scores(checkpoint, atom, edges, context, site=marker is not None)
                    for checkpoint in ballast_models]
        ensembles["ballast"] = ballast.ensemble_choice(rankings)
        ensembles["ensemble"] = ballast.ensemble_choice([*rankings, (score, penalty, threshold)])
    return top, float(score[top]), penalty, threshold, ensembles


def run(request):
    row, arms, unions, model, ballast_models, native_path, root, output, metadata_free, single = request
    torch.set_num_threads(1)
    panel, key = row["panel"], row["key"]
    source = root / "allowed" / panel / key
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
        elements = np.asarray([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        marker, marker_elements = None, None
        if row["site"]:
            with np.load(source / "marker.npz") as data:
                marker, marker_elements = data["points"], data["elements"]
        molecules, xyz, rows = read_shortlists(arms, panel, key, graph)
        if metadata_free:
            for label, members in unions.items():
                rows[label] = np.unique(np.concatenate([rows[member] for member in members]))
            if not single:
                rows["union"] = np.arange(len(xyz))
        native = precision.library(native_path)
        rec = Receptor.from_cif(receptor)
        results, written, ensemble_results = {}, {}, {}

        def write(index, name):
            if index in written:
                for suffix in ("", "-fender"):
                    (destination / f"{name}{suffix}.sdf").write_bytes(
                        (destination / f"{written[index]}{suffix}.sdf").read_bytes())
            else:
                write_and_correct(placed(molecules[index], xyz[index]), graph, rec, destination, name)
                written[index] = name

        for label, ids in rows.items():
            saved = None if metadata_free else metadata(*arms[label], panel, key, len(ids))
            rank, score, penalty, threshold, ensembles = choose(model, receptor, ligand, names, xyz[ids], elements, native,
                                                                 marker, marker_elements, saved, metadata_free=metadata_free,
                                                                 ballast_models=ballast_models)
            name = "rigging" if single else f"{label}-rigging"
            write(int(ids[rank]), name)
            results[label] = dict(rank=rank + 1, count=len(ids), score=score, penalty=penalty, threshold=threshold)
            for method, selected in ensembles.items():
                name = method if single else f"{label}-{method}"
                write(int(ids[selected]), name)
                ensemble_results.setdefault(label, {})[method] = selected + 1
        result = dict(status=0, selections=results, metadata_free=metadata_free, seconds=time.perf_counter() - start)
        if ballast_models:
            result["ensemble_selections"] = ensemble_results
        receipt.write_text(json.dumps(result))
        return panel, key, "ok", {label: detail["rank"] for label, detail in results.items()}
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ballast", type=Path, action="append", default=[], help="Two existing Ballast ensemble checkpoints")
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--source", type=Path, help="Synthesis directory with shortlist/poses.sdf and ranking.json")
    origin.add_argument("--arm", action="append", metavar="LABEL=DIRECTORY[:FILE_STEM]")
    parser.add_argument("--metadata-free", action="store_true", help="Rank poses with unavailable search metadata masked")
    parser.add_argument("--union", action="append", default=[], metavar="NAME=ARM,ARM")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--panels", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    single = args.source is not None
    try:
        arms = {"shortlist": (args.source.resolve(), "poses")} if single else read_arms(args.arm)
        unions = read_unions(args.union, arms)
        if unions and not args.metadata_free:
            raise ValueError("Merged-pool inference requires --metadata-free")
    except ValueError as error:
        parser.error(str(error))
    if not 1 <= args.workers <= 256 or args.limit < 0:
        parser.error("Invalid worker or case limit")
    if args.ballast and (args.metadata_free or len(args.ballast) != 2 or len({path.resolve() for path in args.ballast}) != 2):
        parser.error("Provide two distinct Ballast checkpoints with exact shortlist metadata")
    roster = args.roster or (next(iter(arms.values()))[0] / "roster.json")
    if not roster.is_file() and args.roster is None:
        roster = args.root / "allowed/roster.json"
    rows = json.loads(roster.read_text())
    if args.panels:
        rows = [row for row in rows if row["panel"] in args.panels]
    rows.sort(key=lambda row: hashlib.sha256(("rigging-eval17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    configuration = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                         arms={label: [str(directory), filename] for label, (directory, filename) in arms.items()},
                         unions=unions, metadata_free=args.metadata_free, native=str(args.native.resolve()),
                         root=str(args.root.resolve()))
    if args.ballast:
        configuration["ballast_sha256"] = [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.ballast]
    if manifest.exists() and json.loads(manifest.read_text()) != configuration:
        raise ValueError("Existing Rigging output was created with different inputs")
    manifest.write_text(json.dumps(configuration, indent=2))
    (args.output / "roster.json").write_text(json.dumps(rows))
    (args.output / "finished").unlink(missing_ok=True)
    models = tuple(path.resolve() for path in args.ballast)
    requests = [(row, arms, unions, args.model.resolve(), models, args.native.resolve(), args.root.resolve(),
                 args.output.resolve(), args.metadata_free, single) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, requests, chunksize=2):
            print(*result, flush=True)
    (args.output / "finished").touch()


if __name__ == "__main__":
    main()
