"""Run fresh matched native search with the wide shortlist ranker and ensemble."""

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
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "synthesis-spinnaker-fresh")
    args = parser.parse_args()
    model = ROOT / "ballast-spinnaker.pt"
    teacher = ROOT / "quay-2807.txt"
    receipt = json.loads(model.with_suffix(".json").read_text())
    if hashlib.sha256(teacher.read_bytes()).hexdigest() != receipt["teacher_sha256"]:
        parser.error("Spinnaker teacher checkpoint mismatch")
    rows = json.loads((ROOT / "tessera-boxes.json").read_text())
    rows.sort(key=lambda row: hashlib.sha256(("spinnaker-fresh17" + row["panel"] + row["key"]).encode()).digest())
    if args.limit:
        rows = rows[:args.limit]
    args.output.mkdir(exist_ok=True)
    (args.output / "roster.json").write_text(json.dumps(rows))
    requests = [(row, args.binary, teacher, ROOT / "ballast-secondary.pt", args.output, None, {}, False,
                 ROOT / "ballast-expanded.pt", None, {}) for row in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(partial(run, spinnaker_model=model), requests, chunksize=2):
            print(*result, flush=True)
    (args.output / "finished").touch()
