"""Rerank exact saved native shortlists and measure compact/large model latency."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import gemmi
import numpy as np
import torch

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import ballast, precision, rigging, sloop
from docking.refine.choice._site_inputs import Receptor
from evaluate_flotilla import read_shortlists
from evaluate_rigging import metadata
from synthesize import NATIVE, ROOT, placed, write_and_correct


def model_size(model):
    return dict(parameters=sum(p.numel() for p in model.parameters()),
                weight_bytes=sum(p.numel() * p.element_size() for p in model.parameters()))


def select(ranking):
    score, penalty, threshold = ranking
    adjusted = score - penalty * np.log1p(np.arange(len(score)))
    best = int(adjusted.argmax())
    return best if adjusted[best] - adjusted[0] >= threshold else 0


def run(request):
    row, source_root, student, checkpoints, large, native_path, root, output = request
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
        molecules, xyz, rows = read_shortlists({"shortlist": (source_root, "poses")}, panel, key, graph)
        ids = rows["shortlist"]
        poses = xyz[ids]
        energy, adjustment, displacement = metadata(source_root, "poses", panel, key, len(ids))
        native = precision.library(native_path)
        before = time.perf_counter()
        atom, edges, box, geometry, context = rigging.coordinate_contexts(receptor, ligand, names, poses, elements,
                                                                        energy, adjustment, displacement, native=native,
                                                                        marker=marker, marker_elements=marker_elements)
        feature_seconds = time.perf_counter() - before

        before = time.perf_counter()
        sizes = {"sloop": model_size(sloop.load(str(student))[0])}
        if checkpoints:
            components = [model_size(ballast.load(str(path))[0]) for path in checkpoints]
            sizes["ballast"] = {key: sum(component[key] for component in components) for key in components[0]}
            sizes["ensemble"] = {key: sizes["ballast"][key] + sizes["sloop"][key] for key in sizes["sloop"]}
        if large is not None:
            sizes["rigging"] = model_size(rigging.load(str(large))[0])
        load_seconds = time.perf_counter() - before

        before = time.perf_counter()
        student_ranking = sloop.scores(student, atom, edges, box, geometry)
        ranks = {"sloop": select(student_ranking)}
        latency = {"sloop": time.perf_counter() - before}
        if checkpoints:
            before = time.perf_counter()
            rankings = [ballast.scores(path, atom, edges, context, site=marker is not None) for path in checkpoints]
            ranks["ballast"] = ballast.ensemble_choice(rankings)
            latency["ballast"] = time.perf_counter() - before
            before = time.perf_counter()
            ranks["ensemble"] = ballast.ensemble_choice([*rankings, student_ranking])
            latency["ensemble"] = latency["sloop"] + latency["ballast"] + (time.perf_counter() - before)
        if large is not None:
            before = time.perf_counter()
            ranks["rigging"] = select(rigging.scores(large, atom, edges, box, geometry))
            latency["rigging"] = time.perf_counter() - before

        before = time.perf_counter()
        rec = Receptor.from_cif(receptor)
        written = {}
        for name, rank in ranks.items():
            index = int(ids[rank])
            if index in written:
                for suffix in ("", "-fender"):
                    (destination / f"{name}{suffix}.sdf").write_bytes(
                        (destination / f"{written[index]}{suffix}.sdf").read_bytes())
            else:
                write_and_correct(placed(molecules[index], xyz[index]), graph, rec, destination, name)
                written[index] = name
        result = dict(status=0, ranks={name: rank + 1 for name, rank in ranks.items()}, count=len(ids),
                      size=sizes, model_seconds=latency, feature_seconds=feature_seconds, load_seconds=load_seconds,
                      write_correct_seconds=time.perf_counter() - before, seconds=time.perf_counter() - start)
        receipt.write_text(json.dumps(result))
        return panel, key, "ok", result["ranks"], {name: round(value * 1000., 2) for name, value in latency.items()}
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ballast", type=Path, action="append", default=[])
    parser.add_argument("--rigging", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--panels", nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.ballast and (len(args.ballast) != 2 or len({path.resolve() for path in args.ballast}) != 2):
        parser.error("Provide two distinct final-nine Ballast ensemble checkpoints")
    if not 1 <= args.workers <= 256 or args.limit < 0:
        parser.error("Invalid worker or case limit")
    roster = args.roster or args.source / "roster.json"
    if not roster.is_file() and args.roster is None:
        roster = args.root / "allowed/roster.json"
    rows = json.loads(roster.read_text())
    if args.panels:
        rows = [row for row in rows if row["panel"] in args.panels]
    rows.sort(key=lambda row: hashlib.sha256(("sloop-eval17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    configuration = dict(model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), source=str(args.source.resolve()),
                         ballast_sha256=[hashlib.sha256(path.read_bytes()).hexdigest() for path in args.ballast],
                         rigging_sha256=hashlib.sha256(args.rigging.read_bytes()).hexdigest() if args.rigging else None,
                         native=str(args.native.resolve()), root=str(args.root.resolve()), workers=args.workers)
    if manifest.exists() and json.loads(manifest.read_text()) != configuration:
        raise ValueError("Existing Sloop output was created with different inputs")
    manifest.write_text(json.dumps(configuration, indent=2))
    (args.output / "roster.json").write_text(json.dumps(rows))
    (args.output / "finished").unlink(missing_ok=True)
    checkpoints = tuple(path.resolve() for path in args.ballast)
    large = args.rigging.resolve() if args.rigging else None
    requests = [(row, args.source.resolve(), args.model.resolve(), checkpoints, large, args.native.resolve(),
                 args.root.resolve(), args.output.resolve()) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, requests, chunksize=2):
            print(*result, flush=True)
    (args.output / "finished").touch()


if __name__ == "__main__":
    main()
