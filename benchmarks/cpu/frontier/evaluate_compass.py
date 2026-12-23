"""Compare the global interaction field with a pocket-conditioned field."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from docking.refine import compass
from evaluate_keel import ROOT, run as compare


def run(request):
    row, binary, global_field, global_strength, model, strength, fitted_strength, output, single = request
    start = time.perf_counter()
    panel, key = row["panel"], row["key"]
    source = ROOT / "allowed" / panel / key
    destination = output / panel / key
    receipt = destination / "result.json"
    if receipt.exists():
        return panel, key, "cached"
    try:
        marker, elements = None, None
        if row["site"]:
            with np.load(source / "marker.npz") as data:
                marker, elements = data["points"], data["elements"]
        features = compass.context(source / "receptor.cif", source / "ligand.cif", row["center"], row["size"], marker, elements)
        with TemporaryDirectory() as temporary:
            field = Path(temporary) / "compass.txt"
            weights = compass.write_field(model, features, field)
            context_seconds = time.perf_counter() - start
            feature_binary = binary.parent / "docking-pair-features"
            scoring = dict(control=(global_field, feature_binary, global_strength),
                           compass=(field, feature_binary, fitted_strength))
            result = compare((row, binary, ROOT / "quay-2807.txt", ROOT / "ballast-secondary.pt", output,
                              "compass", dict(pair_field=field, pair_strength=strength), False,
                              ROOT / "ballast-expanded.pt", scoring,
                              dict(pair_field=global_field, pair_strength=global_strength)),
                             modes=("compass",) if single else None)
        detail = json.loads(receipt.read_text())
        detail.update(context_seconds=context_seconds, mixture=weights.tolist(), search_strength=strength,
                      score_strength=fitted_strength)
        receipt.write_text(json.dumps(detail))
        return result
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        destination.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(dict(status=1, error=repr(error))))
        return panel, key, "failed", repr(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--global-field", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--panels", nargs="+")
    parser.add_argument("--strength", type=float, help="Override the fitted residual strength for search")
    parser.add_argument("--single", action="store_true", help="Reuse an existing matched global-field run")
    parser.add_argument("--output", type=Path, default=ROOT / "synthesis-compass")
    args = parser.parse_args()
    fitted_strength = float(compass.load(str(args.model.resolve()))["strength"])
    strength = fitted_strength if args.strength is None else args.strength
    if not 0. <= strength <= 8.:
        parser.error("Invalid field strength")
    global_strength = float(json.loads(args.global_field.with_suffix(".json").read_text())["strength"])
    rows = json.loads((ROOT / "tessera-boxes.json").read_text())
    if args.panels:
        rows = [row for row in rows if row["panel"] in args.panels]
    rows.sort(key=lambda row: hashlib.sha256(("compass-eval17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    output = args.output
    output.mkdir(exist_ok=True)
    (output / "roster.json").write_text(json.dumps(rows))
    requests = [(row, args.binary, args.global_field, global_strength, args.model, strength, fitted_strength,
                 output, args.single) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run, requests, chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
