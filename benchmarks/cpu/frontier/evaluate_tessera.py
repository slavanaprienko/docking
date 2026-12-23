"""Compare the learned native pair field against ordinary matched docking."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

from evaluate_keel import ROOT, run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--quay", type=Path, required=True)
    parser.add_argument("--ballast", type=Path)
    parser.add_argument("--other-ballast", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--name", default="tessera", help="Name for the field arm and its output directory")
    parser.add_argument("--single", action="store_true", help="Evaluate only the field arm against an existing ordinary run")
    parser.add_argument("--search-strength", type=float, help="Override the fitted field magnitude during search")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    strength = float(json.loads(args.field.with_suffix(".json").read_text())["strength"])
    if not 0. <= strength <= 8.:
        parser.error("Invalid fitted field strength")
    search_strength = strength if args.search_strength is None else args.search_strength
    if not 0. <= search_strength <= 8.:
        parser.error("Invalid search field strength")
    if args.other_ballast is not None and args.ballast is None:
        parser.error("A second Ballast model requires the first")
    rows = json.loads((ROOT / "tessera-boxes.json").read_text())
    rows.sort(key=lambda row: hashlib.sha256(("tessera-eval17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    variant = args.name if search_strength else None
    output = args.output or ROOT / ("synthesis-" + args.name if variant else "synthesis-unified")
    output.mkdir(exist_ok=True)
    (output / "roster.json").write_text(json.dumps(rows))
    options = dict(pair_field=args.field, pair_strength=search_strength) if variant else {}
    pair_scoring = (args.field, args.binary.parent / "docking-pair-features", strength) if variant else None
    requests = [(row, args.binary, args.quay, args.ballast, output, variant, options, False, args.other_ballast, pair_scoring, {})
                for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        evaluator = partial(run, modes=(variant,) if args.single and variant else None)
        for result in pool.map(evaluator, requests, chunksize=2):
            print(*result, flush=True)
    (output / "finished").touch()
