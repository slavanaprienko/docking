"""Rank complete external validation pools, with a separate count by protein."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from docking.plumbline.basis import Terms
from docking.plumbline.model import Score
from .generate import roster
from .extend import combine, specification


def read(root, row, spec):
    f = root / "features" / (row["pair"] + ".npz")
    if not f.exists():
        return None
    with np.load(f) as z:
        if str(z["signature"]) != spec["signature"]:
            raise ValueError("Validation signature mismatch")
        return Terms(tuple(spec["names"]), combine(z["x"], spec, row["pair"])), z["rmsd"], z["baseline"]


def rank(row, *, root, spec, models):
    data = read(root, row, spec)
    if data is None:
        return row, None
    terms, y, baseline = data
    ids = {
        "native": int(baseline[0]),
        "native9": int(baseline[np.argmin(y[baseline[:9]])]),
        "pool": int(y.argmin()),
    }
    for name, model in models.items():
        scores = model(terms)
        ids[name] = int(scores.argmax())
    return row, {key: float(y[i]) for key, i in ids.items()}


def metric(rows, methods):
    report = {}
    for redock, label in ((None, "all"), (False, "cross"), (True, "redock")):
        subset = [(r, d) for r, d in rows if redock is None or r["redock"] == redock]
        count = len(subset)
        if not count:
            continue
        families = defaultdict(list)
        for r, d in subset:
            families[r["family"]].append(d)
        group = {}
        for name in methods:
            values = np.array([d[name] if d else np.inf for r, d in subset])
            mean = np.mean(
                [sum(bool(d and d[name] <= 2.0) for d in ds) / len(ds) for ds in families.values()]
            )
            group[name] = dict(
                correct=int((values <= 2.0).sum()),
                sub1=int((values <= 1.0).sum()),
                percent=round(float(100 * (values <= 2.0).mean()), 3),
                per_protein=round(100 * float(mean), 3),
            )
        report[label] = dict(
            n=count, proteins=len(families), missing=sum(d is None for _, d in subset), scores=group
        )
    return report


def run(args):
    spec = specification(args.root, tuple(args.add))
    models, hashes = {}, {}
    for path in args.models:
        label = path.parent.name + "/" + path.stem
        if label in models:
            raise ValueError("Repeated model name")
        models[label] = Score.load(path)
        hashes[label] = sha256(path.read_bytes()).hexdigest()
    job = partial(rank, root=args.root, spec=spec, models=models)
    rows = [r for r in roster()[: args.limit] if r["split"] == "valid"]
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(job, rows))
    methods = ["native", "native9", "pool", *models]
    summary = metric(records, methods)
    for task, group in summary.items():
        print(task, group["n"], "missing", group["missing"])
        for method, stats in group["scores"].items():
            print(
                f"{method:<22s} {stats['correct']:5d}  {stats['percent']:6.2f}%  "
                f"{stats['per_protein']:6.2f}% mean per protein"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(geometry=summary, models=hashes, rows=records)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--add", nargs="+", default=[])
    p.add_argument("--workers", type=int, default=2)
    run(p.parse_args())
