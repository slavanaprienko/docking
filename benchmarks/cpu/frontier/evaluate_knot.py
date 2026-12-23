"""Apply Knot to exact saved paired shortlists using permitted inputs only."""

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
from docking.refine import knot, weft_rank


ROOT = Path("build/frontier")


def run(request):
    row, root, saved, output, model, baseline, report, minimum_rotors = request
    panel, key = row["panel"], row["key"]
    source = root / "allowed" / panel / key
    destination = output / panel / key
    destination.mkdir(parents=True, exist_ok=True)
    receipt = destination / "result.json"
    if receipt.is_file():
        return panel, key, "cached"
    start = time.perf_counter()
    try:
        # Initialize the tree library before importing the physical correction
        # helpers and their Torch-dependent ranking modules.
        knot.load(str(model))
        if baseline is not None:
            weft_rank.load(str(baseline))
        data = weft_rank.read_pair(saved / panel / key / "pair.npz")
        if data["configuration"] != report["search_configuration"]:
            raise ValueError("Saved paired search differs from external training configuration")
        receptor, ligand = source / "receptor.cif", source / "ligand.cif"
        graph = heavy_graph(read_ccd_block(gemmi.cif.read_file(str(ligand)).sole_block())[0])
        rotors = int(rdMolDescriptors.CalcNumRotatableBonds(graph))
        names = tuple(atom.GetProp("ccd_name") for atom in graph.GetAtoms())
        if data["names"] != names or data["rotors"] != rotors or rotors < minimum_rotors:
            raise ValueError("Saved paired shortlist differs from permitted query chemistry")
        base = weft_rank.pair_features(data["arms"], data["diagnostics"], rotors, data["budget"])
        feature_start = time.perf_counter()
        network = knot.Network.from_files(receptor, ligand)
        values = network.transform(base.xyz, names=names)
        pool = knot.augmented_pool(base, values)
        network_seconds = time.perf_counter() - feature_start
        selection_start = time.perf_counter()
        selected = knot.select(model, pool, report)
        choices = dict(control_ballast=pool.incumbent, weft_ballast=pool.weft_incumbent,
                       knot=selected["candidate"], knot_gated=selected["gated"])
        if baseline is not None:
            ablation = weft_rank.select(baseline, base, {"rule": report["baseline"]["rule"]})
            choices.update(paired=ablation["candidate"], paired_gated=ablation["gated"])
        else:
            ablation = None
        selection_seconds = time.perf_counter() - selection_start
        from benchmarks.cpu.frontier.synthesize import placed, write_and_correct

        rec = network.environment.receptor
        written = {}
        indices = {}
        for label, index in choices.items():
            name = label.replace("_", "-")
            if index in written:
                for suffix in (".sdf", "-fender.sdf"):
                    (destination / f"{name}{suffix}").write_bytes((destination / f"{written[index]}{suffix}").read_bytes())
            else:
                write_and_correct(placed(graph, pool.xyz[index].astype(float)), graph, rec, destination, name)
                written[index] = name
            indices[name] = dict(arm=weft_rank.ARMS[pool.origins[index]], rank=int(pool.ranks[index]) + 1)
        descriptors = {label: dict(zip(knot.FEATURE_NAMES, values[index].tolist(), strict=True))
                       for label, index in choices.items() if label in ("control_ballast", "knot", "knot_gated")}
        result = dict(status=0, rotors=rotors, budget=data["budget"], union_count=len(pool.xyz),
                      selections=selected, ablation=ablation, indices=indices, network=descriptors,
                      network_seconds=network_seconds, selection_seconds=selection_seconds,
                      seconds=time.perf_counter() - start)
        temporary = receipt.with_suffix(".tmp")
        temporary.write_text(json.dumps(result))
        temporary.replace(receipt)
        return panel, key, "ok", indices["knot"], indices["knot-gated"]
    except Exception as error:
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Matched paired ranker from the Knot ablation")
    parser.add_argument("--saved", type=Path, required=True, help="Directory of exact pair.npz sidecars")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--min-rotors", type=int, default=0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0 or args.min_rotors < 0:
        parser.error("Invalid Knot evaluation settings")
    model = args.model.resolve()
    report = json.loads(model.with_suffix(".json").read_text())
    if report["version"] != 1 or report["model_sha256"] != weft_rank.sha256(model):
        raise ValueError("Knot ranker differs from external training receipt")
    if report["feature_manifest"]["source_sha256"] != weft_rank.sha256(Path(knot.__file__)):
        raise ValueError("Knot descriptors differ from external ranker training")
    baseline = args.baseline.resolve() if args.baseline else None
    if baseline is not None and report["baseline"]["model_sha256"] != weft_rank.sha256(baseline):
        raise ValueError("Baseline ranker differs from matched external ablation receipt")
    roster = args.roster or args.saved / "roster.json"
    rows = [row for row in json.loads(roster.read_text()) if row["site"]
            and row.get("rotors", args.min_rotors) >= args.min_rotors]
    rows.sort(key=lambda row: hashlib.sha256(("knot-eval17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(model_sha256=report["model_sha256"], baseline_sha256=weft_rank.sha256(baseline) if baseline else None,
                  search_configuration=report["search_configuration"], saved=str(args.saved.resolve()),
                  min_rotors=args.min_rotors, roster_sha256=weft_rank.sha256(roster))
    manifest = args.output / "configuration.json"
    if manifest.is_file() and json.loads(manifest.read_text()) != config:
        raise ValueError("Existing Knot output belongs to another saved search or model")
    manifest.write_text(json.dumps(config, indent=2))
    (args.output / "roster.json").write_text(json.dumps(rows))
    (args.output / "finished").unlink(missing_ok=True)
    requests = [(row, args.root.resolve(), args.saved.resolve(), args.output.resolve(), model, baseline,
                 report, args.min_rotors) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, requests, chunksize=1):
            print(*result, flush=True)
    (args.output / "finished").touch()


if __name__ == "__main__":
    main()
