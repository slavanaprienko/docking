"""Apply a paired Weft ranker and confidence gate to allowed benchmark inputs only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import gemmi
import numpy as np
from rdkit.Chem import rdMolDescriptors

from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from docking.refine import weft_rank
from docking.refine.choice._site_inputs import Receptor


ROOT = Path("build/frontier")


def run(request):
    row, root, output, model, report, models, saved, budget, minimum_rotors = request
    panel, key = row["panel"], row["key"]
    source = root / "allowed" / panel / key
    destination = output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    start = time.perf_counter()
    try:
        # Initialize LightGBM before loading Torch-dependent native rankers.
        weft_rank.load(str(model))
        if report["rule"]["metric"] == "gate":
            weft_rank.load(str(model.with_name(model.stem + "-gate.txt")), True)
        receptor, ligand = source / "receptor.cif", source / "ligand.cif"
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        rotors = int(rdMolDescriptors.CalcNumRotatableBonds(graph))
        if rotors < minimum_rotors:
            raise ValueError("Benchmark query is outside the selected flexible-ligand scope")
        names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
        elements = np.asarray([atom.GetAtomicNum() for atom in graph.GetAtoms()])
        if saved is not None:
            data = weft_rank.read_pair(saved / panel / key / "pair.npz")
            if (data["names"] != names or data["rotors"] != rotors
                    or data["configuration"] != report["search_configuration"]):
                raise ValueError("Saved paired metadata was produced by different query or search settings")
            arms, diagnostics, budget = data["arms"], data["diagnostics"], data["budget"]
        else:
            with np.load(source / "marker.npz", allow_pickle=False) as data:
                marker, marker_elements = data["points"], data["elements"]
            low, high = marker.min(0), marker.max(0)
            center = row.get("center", (low + high) / 2.)
            size = row.get("size", np.maximum(20., high - low + 8.))
            binary, native, model_dir, quay_model, checkpoints, ranker = models
            config = report["search_configuration"]
            arms, diagnostics = weft_rank.generate(receptor, ligand, names, elements, marker, marker_elements,
                                                  center, size, binary=binary, native_path=native, model_dir=model_dir,
                                                  quay_model=quay_model, ballast_models=checkpoints, ranker=ranker,
                                                  budget=budget, seed=config["seed"], limit=config["weft_limit"])
            weft_rank.save_pair(destination / "pair.npz", arms, diagnostics, names, rotors, budget, config=config)
        pool = weft_rank.pair_features(arms, diagnostics, rotors, budget)
        selected = weft_rank.select(model, pool, report)
        from synthesize import placed, write_and_correct
        import torch

        torch.set_num_threads(1)
        rec = Receptor.from_cif(receptor)
        poses = {label: arms[label]["xyz"][0] for label in weft_rank.ARMS}
        poses.update({label + "-ballast": arms[label]["xyz"][int(arms[label]["chosen"])] for label in weft_rank.ARMS})
        poses["paired"] = pool.xyz[selected["candidate"]]
        poses["paired-gated"] = pool.xyz[selected["gated"]]
        written = {}
        for label, xyz in poses.items():
            identity = np.asarray(xyz, dtype=np.float32).tobytes()
            if identity in written:
                for suffix in ("", "-fender"):
                    (destination / f"{label}{suffix}.sdf").write_bytes(
                        (destination / f"{written[identity]}{suffix}.sdf").read_bytes())
            else:
                write_and_correct(placed(graph, np.asarray(xyz, dtype=np.float64)), graph, rec, destination, label)
                written[identity] = label
        result = dict(status=0, rotors=rotors, budget=budget, union_count=len(pool.xyz), diagnostics=diagnostics,
                      selections=selected, indices={name: dict(arm=weft_rank.ARMS[pool.origins[selected[name]]],
                                                              rank=int(pool.ranks[selected[name]]) + 1)
                                                     for name in ("candidate", "gated", "incumbent", "weft")},
                      seconds=time.perf_counter() - start)
        receipt.write_text(json.dumps(result))
        return panel, key, "ok", result["indices"]["candidate"], result["indices"]["gated"], selected["replaced"]
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--binary", type=Path)
    source.add_argument("--saved", type=Path, help="Earlier benchmark folder containing exact per-case pair.npz archives")
    parser.add_argument("--quay", type=Path)
    parser.add_argument("--ballast", type=Path, action="append", default=[])
    parser.add_argument("--native", type=Path, default=Path("build/libdocking-rigid.dylib"))
    parser.add_argument("--models", type=Path, default=Path("benchmarks/weights/refinement"))
    parser.add_argument("--ranker", type=Path, default=Path("benchmarks/weights/pose-pool.fdpose"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--budget", choices=("quarter", "half", "full"), default="quarter")
    parser.add_argument("--min-rotors", type=int, default=4)
    parser.add_argument("--panels", nargs="+")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not 1 <= args.workers <= 256 or args.limit < 0 or args.min_rotors < 0:
        parser.error("Invalid evaluation settings")
    model = args.model.resolve()
    report = json.loads(model.with_suffix(".json").read_text())
    if report["version"] != 1 or report["model_sha256"] != weft_rank.sha256(model):
        raise ValueError("Paired ranker differs from its external model receipt")
    if report["rule"]["metric"] == "gate":
        gate = model.with_name(model.stem + "-gate.txt")
        if report["gate_sha256"] != weft_rank.sha256(gate):
            raise ValueError("Paired gate differs from its external model receipt")
    models = None
    if args.binary is not None:
        if args.quay is None or len(args.ballast) != 2 or len({path.resolve() for path in args.ballast}) != 2:
            parser.error("Matched native generation requires Quay and two Ballast checkpoints")
        models = (args.binary.resolve(), args.native.resolve(), args.models.resolve(), args.quay.resolve(),
                  tuple(path.resolve() for path in args.ballast), args.ranker.resolve())
        binary, native, _, quay_model, checkpoints, ranker = models
        if report["search_configuration"]["fingerprints"] != weft_rank.fingerprints(binary, native, quay_model, checkpoints, ranker):
            raise ValueError("Native generation inputs differ from the external paired-search training configuration")
    saved = args.saved.resolve() if args.saved else None
    roster = args.roster or ((saved / "roster.json") if saved else args.root / "keel-boxes.json")
    rows = [row for row in json.loads(roster.read_text()) if row["site"] and row.get("rotors", args.min_rotors) >= args.min_rotors]
    if args.panels:
        rows = [row for row in rows if row["panel"] in args.panels]
    rows.sort(key=lambda row: hashlib.sha256(("weft-pair-eval17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "configuration.json"
    config = dict(model_sha256=report["model_sha256"], gate_sha256=report["gate_sha256"], search=report["search_configuration"],
                  saved=str(saved) if saved else None, budget=args.budget, min_rotors=args.min_rotors)
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing paired benchmark output belongs to a different configuration")
    manifest.write_text(json.dumps(config, indent=2))
    (args.output / "roster.json").write_text(json.dumps(rows))
    (args.output / "finished").unlink(missing_ok=True)
    requests = [(row, args.root.resolve(), args.output.resolve(), model, report, models, saved,
                 args.budget, args.min_rotors) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, requests, chunksize=1):
            print(*result, flush=True)
    (args.output / "finished").touch()


if __name__ == "__main__":
    main()
