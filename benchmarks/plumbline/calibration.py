"""Separate physical measurements, fitted weights and sample size on fixed poses.

Fit only the training partition. Freeze every equation before reading any
validation targets. Each treatment ranks the entire original search pool.
No contact-force updates, pose voting, displacement or geometry repair.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from docking.plumbline.laws import DORY as PANEL
from docking.plumbline.model import Score
from .extend import specification
from .fit import Batch, bounds, data, fit
from .generate import ROSTER, roster
from .validate import metric, read


SETTINGS = dict(
    ridge=0.033,
    balance=0.45,
    width=1.6,
    marginal=0.55,
    use_box=True,
    steps=95,
    constrained=True,
)


def signed_scale(spread, names):
    """An equal-weight control with hand-chosen signs, without native labels.

    Measure the variation of each term across poses of the current query.
    The control gives all 16 a unit weight after conversion to comparable units.
    """
    directions = {(None, 0.0): -1.0, (0.0, None): 1.0}
    weights = np.array([directions[bound] for bound in bounds(names)])
    scale = np.maximum(spread, 0.012)
    return weights / scale


def blind_variance(row, *, root, columns):
    """Measure the spread of a whole search pool without reading the answer field."""
    if row["split"] != "train":
        raise ValueError("Scale estimates must use training inputs")
    f = root / "features" / (row["pair"] + ".npz")
    if not f.exists():
        return None
    with np.load(f) as features:
        return np.var(features["x"][:, columns], axis=0, dtype=float)


def unfitted_control(args, spec):
    cols = [spec["names"].index(n) for n in PANEL]
    before = [row for row in roster()[: args.limit] if row["split"] == "train"]
    job = partial(blind_variance, root=args.root, columns=cols)
    with ThreadPoolExecutor(args.workers) as pool:
        values = [x for x in pool.map(job, before) if x is not None]
    rms = np.sqrt(np.mean(values, axis=0))
    return signed_scale(rms, PANEL), cols


def evaluate(row, *, root, spec, equations):
    if row["split"] != "valid":
        raise ValueError("Only validation examples may be scored")
    item = read(root, row, spec)
    if item is None:
        return row, None
    terms, rmsd, base = item
    x = terms.matrix
    if terms.names != spec["names"]:
        raise ValueError("Changed contact order")
    columns = [terms.names.index(k) for k in PANEL]
    anchor = x[:, columns]
    indices = {
        "native": int(base[0]),
        "energy_only": int(anchor[:, 0].argmin()),
        "directions": int(
            (anchor @ signed_scale(anchor.std(0, dtype=float), PANEL)).argmax()
        ),
        "pool": int(rmsd.argmin()),
    }
    for name, (weights, ids) in equations.items():
        values = np.einsum("ij,j->i", x if ids is None else x[:, ids], weights)
        if not np.isfinite(values).all():
            raise ValueError("Invalid score")
        indices[name] = int(values.argmax())
    return row, {key: float(rmsd[i]) for key, i in indices.items()}


def subset(batch, n, columns):
    rows = batch.rows[:n]
    if n > len(batch) or not all(row["split"] == "train" for row in rows):
        raise ValueError("Invalid training cohort")
    ids = [batch.names.index(key) for key in columns]
    x = batch.x[:n]
    if columns != batch.names:
        x = np.take(x, ids, axis=2)
    return Batch(x, batch.rmsd[:n], batch.log_mass[:n], columns, rows, {})


def train(args):
    batch = data(args.root, args.limit, 96, args.workers)
    names = batch.names
    if len(names) != 367 or set(PANEL).difference(names):
        raise ValueError("Original energy is required for these comparisons")
    saved, equations = {}, {}
    geometry = tuple(k for k in names if k.split(".")[0] in {"native", "box", "shape"})
    chemistry = tuple(k for k in names if k not in geometry)
    sizes = [n for n in (64, 256, 1024, 4096, 7063) if n < len(batch)]
    plans = [
        ("fitted16", len(batch), PANEL),
        ("shape_and_search", len(batch), geometry),
        ("chemistry", len(batch), chemistry),
        *((f"fit{n}", n, names) for n in sizes),
        ("full", len(batch), names),
    ]
    for label, n, columns in plans:
        section = subset(batch, n, columns)
        model, record = fit(section, "full", **SETTINGS, consume=label == "full")
        if tuple(model.weights) != columns:
            raise ValueError("Fit changed the order of the measurements")
        ids = None if columns == names else [names.index(k) for k in columns]
        equations[label] = np.array(list(model.weights.values())), ids
        saved[label] = dict(
            train=n,
            weights=model.weights,
            selection=sha256(
                "\n".join(r["pair"] for r in section.rows).encode()
            ).hexdigest(),
            **record,
        )
        print(label, n, record["parameters"], round(record["seconds"], 1), flush=True)
    return saved, equations


def export_dory(out, record, limit):
    """Save the calibrated sixteen terms as a stand-alone inference model."""
    data = record.copy()
    weights = data.pop("weights")
    if set(weights) != set(PANEL) or data["parameters"] != len(PANEL):
        raise ValueError("Dory requires exactly the sixteen registered terms")
    Score("dory", True, weights).save(out / "dory.json")
    summary = dict(
        registered=ROSTER, limit=limit, additions=[], count=96, options=SETTINGS, **data
    )
    (out / "dory.run.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


def run(args):
    start = monotonic()
    rows = [r for r in roster()[: args.limit] if r["split"] == "valid"]
    spec = specification(args.root, ())
    args.out.mkdir(exist_ok=False, parents=True)
    with threadpool_limits(args.threads):
        control = unfitted_control(args, spec)
        fits, equations = train(args)
        equations["equal16"] = control
        fits["equal16"] = dict(
            train=0,
            weights=dict(zip(PANEL, control[0].tolist(), strict=True)),
            normalization="rms within-query spread, training pools only",
        )
    model = args.out / "fits.json"
    model.write_text(
        json.dumps(dict(roster=ROSTER, fits=fits, config=SETTINGS), allow_nan=False)
        + "\n"
    )
    digest = sha256(model.read_bytes()).hexdigest()
    export_dory(args.out, fits["fitted16"], args.limit)
    print("Frozen", digest, flush=True)
    score = partial(evaluate, root=args.root, spec=spec, equations=equations)
    with threadpool_limits(1), ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(score, rows))
    table = metric(records, ["native", "energy_only", "directions", "pool", *fits])
    for key, item in table["all"]["scores"].items():
        print(key, item["correct"], item["per_protein"])
    if sha256(model.read_bytes()).hexdigest() != digest:
        raise ValueError("Equations changed while scoring")
    (args.out / "calibration.json").write_text(
        json.dumps(
            dict(
                rows=records,
                geometry=table,
                identity=digest,
                seconds=monotonic() - start,
            ),
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, default=44628)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())
