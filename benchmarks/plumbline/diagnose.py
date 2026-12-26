"""Locate ranking failures and quantify sensitivity to groups of terms on validation."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from docking.plumbline.laws import project
from docking.plumbline.model import Score
from .extend import specification
from .generate import roster
from .validate import read, metric

# This removes terms without retraining. Correlated terms can compensate or
# cancel each other, so these comparisons do not add up to a decomposition.
FAMILIES = {
    "search": ("native",),
    "box": ("box",),
    "interaction": ("pair", "angular", "burial", "polar"),
    "distance": ("pair",),
    "direction": ("angular",),
    "solvation": ("burial", "polar"),
    "contacts": ("site", "local", "peak", "min"),
    "capacity": ("site",),
    "shape": ("shape",),
    "internal": ("torsion", "self"),
    "support": ("wake",),
    "shells": ("caravel",),
    "solvent_surface": ("nacre",),
    "direct_surface": ("cove",),
    "water": ("littoral",),
    "relative": ("sounding",),
}


def ablations(model):
    names = list(model.weights)
    tags = ["complete"]
    masks = [np.ones(len(names), bool)]
    for key, groups in FAMILIES.items():
        kept = np.array([n.split(".", 1)[0] not in groups for n in names])
        if not kept.all():
            tags.append("omit_" + key)
            masks.append(kept)
    return tags, dict(
        zip(names, np.column_stack(masks) * np.array(list(model.weights.values()))[:, None], strict=True)
    )


def rank(row, *, root, spec, model, ablated):
    data = read(root, row, spec)
    if data is None:
        return row, None
    terms, rmsd, baseline = data
    t = project(terms, model.family, model.use_box)
    tags, coeffs = ablated
    weights = np.array([coeffs[n] for n in t.names])
    values = t.matrix.astype(float) @ weights
    scores = model(terms)
    if not np.allclose(values[:, 0], scores, rtol=1.0e-8, atol=1.0e-8):
        raise ValueError("Ablation does not reproduce the score")
    order = np.argsort(-scores, kind="stable")
    head = rmsd[order[0]]
    first = {k: float(y) for k, y in zip(tags, rmsd[values.argmax(0)], strict=True)}
    first.update(native=float(rmsd[baseline[0]]), pool=float(rmsd.min()), selected=float(head))
    for count in (9, 50, 128):
        first[f"first_{count}"] = float(rmsd[order[:count]].min())
    return row, first


def run(args):
    spec = specification(args.root, tuple(args.add))
    model = Score.load(args.model)
    ablated = ablations(model)
    job = partial(rank, root=args.root, spec=spec, model=model, ablated=ablated)
    rows = [r for r in roster()[: args.limit] if r["split"] == "valid"]
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(job, rows))
    methods = ["native", "complete", "first_9", "first_50", "first_128", "pool", *ablated[0][1:]]
    report = metric(records, methods)
    report["full_search"] = metric([(r, d) for r, d in records if r["budget"] == "full"], methods)["all"]
    misses = Counter()
    for _, row in records:
        if row is None:
            misses["absent"] += 1
        elif row["selected"] <= 2.0:
            misses["recovered"] += 1
        elif row["pool"] > 2.0:
            misses["absent_in_pool"] += 1
        elif row["selected"] <= 2.5:
            misses["within_half"] += 1
        elif row["selected"] <= 4.0:
            misses["within_two"] += 1
        else:
            misses["wrong_placement"] += 1
    for label in methods:
        print(
            f"{label:<22s}",
            *[group["scores"][label]["correct"] for group in report.values()],
            report["all"]["scores"][label]["per_protein"],
        )
    print("Failures", dict(misses))
    args.output.write_text(
        json.dumps(
            dict(
                geometry=report,
                breakdown=misses,
                model=sha256(args.model.read_bytes()).hexdigest(),
                rows=records,
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--add", nargs="+", default=[])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
