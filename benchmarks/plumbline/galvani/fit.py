"""Fit small analytical residuals on the fixed external training roster.

The motion law, search, and set of voting poses stay fixed. The primary
comparisons add terms to an unchanged prior. Matched recalibrations allow
the previous contact coefficients to move under the same penalty.
"""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from benchmarks.pareto.stage import sha
from benchmarks.plumbline.fit import target, bounds
from benchmarks.plumbline.generate import ROSTER
from benchmarks.plumbline.regatta import pennant, voted
from docking.plumbline.rank import rule

from .fields import SCHEMES, names
from .native import models
from .prepare import digest
from .sample import LIMIT, PARTS, select

FITS = {
    **{name: (False, parts) for name, parts in SCHEMES.items()},
    "recalibrated": (True, ()),
    "recalibrated_network": (True, SCHEMES["network"]),
    "recalibrated_combined": (True, SCHEMES["combined"]),
}
RIDGE = 0.15
MARGIN = 0.9


def read_manifest(root, split, limit=None):
    data = root / (split + ".jsonl")
    spec = root / (split + ".json")
    seal = (root / (split + ".seal")).read_text().splitlines()
    if [sha(data), sha(spec)] != seal:
        raise ValueError("Changed candidate manifest")
    meta = json.loads(spec.read_bytes())
    rows = select(split, limit)
    events = {r["pair"]: r for r in map(json.loads, data.read_bytes().splitlines())}
    if (
        meta["roster"] != ROSTER
        or meta["panel"] != split
        or meta["n"] != len(rows)
        or set(events) != {row["pair"] for row in rows}
        or tuple(meta["analytical"]) != names(PARTS)
    ):
        raise ValueError("Invalid population")
    return rows, events, meta


def read(root, row, events):
    if row["split"] != "train":
        raise ValueError("Only external training rows may enter a fit")
    key = row["pair"]
    e = events[key]
    path = root / "train" / (key + ".npz")
    if e["status"] == "failed":
        return "failed"
    if sha(path) != e["sha"]:
        raise ValueError("Corrupt external training sample")
    with np.load(path) as f:
        if (
            str(f["pair"]) != key
            or str(f["split"]) != "train"
            or str(f["roster"]) != ROSTER
        ):
            raise ValueError("Mismatched training example")
        y = f["labels"]
        if not ((y <= 2).any() and (y > 2).any()):
            return "no_contrast"
        if not f["supplied"].all():
            return "preparation"
        return y, f["d2"], f["score"], f["base"], f["field"]


def allocate(count, dim):
    # Padded rows have zero voter mass. No label is imputed.
    return dict(
        x=np.zeros((count, LIMIT, dim), np.float32),
        y=np.full((count, LIMIT), np.inf),
        duplicate=np.ones((count, LIMIT)),
        kernel=np.zeros((count, LIMIT, LIMIT), np.float32),
    )


def matrix(root, weights, *, limit=None):
    rows, events, spec = read_manifest(root, "train", limit)
    prior = models(weights)["lugsail"]
    if tuple(spec["contact"]) != tuple(prior.weights) or spec["weights"][
        "lugsail"
    ] != sha(weights / "lugsail.json"):
        raise ValueError("Contact score changed")
    start = perf_counter()
    policy = rule("mode")
    # Include the control logit as a separate, unaltered offset.
    order = ("control", *prior.weights, *names(PARTS))
    if len(set(order)) != len(order):
        raise ValueError("Duplicate fitted terms")
    table = allocate(len(rows), len(order))
    kept = []
    skip = Counter()
    with ThreadPoolExecutor(5) as pool:
        for offset in range(0, len(rows), 160):
            section = rows[offset : offset + 160]
            for row, values in zip(
                section,
                pool.map(partial(read, root, events=events), section),
                strict=True,
            ):
                if isinstance(values, str):
                    skip[values] += 1
                    continue
                y, d2, score, base, fields = values
                n = len(y)
                idx = len(kept)
                if (
                    not 2 <= n <= LIMIT
                    or d2.shape != (n, n)
                    or not np.isfinite(y).all()
                ):
                    raise ValueError("Invalid training measurements")
                x = np.column_stack((score, base, fields))
                if not np.isfinite(x).all():
                    raise ValueError("Nonfinite training design")
                table["x"][idx, :n] = x - x.mean(0)
                table["y"][idx, :n] = y
                table["kernel"][idx, :n, :n] = np.exp(
                    -0.5 * d2.astype(float) / policy.width**2
                )
                table["duplicate"][idx, :n] = (
                    np.exp(-0.5 * d2.astype(float) / policy.duplicate**2).sum(0)
                    ** policy.attenuation
                )
                kept.append(row)
            if offset % 1600 == 0 or offset + 160 >= len(rows):
                print(
                    "loaded",
                    offset + len(section),
                    len(kept),
                    dict(skip),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
    if not kept or len(kept) + sum(skip.values()) != len(rows):
        raise ValueError("No eligible training lists")
    arrays = {k: v[: len(kept)] for k, v in table.items()}
    membership = "".join(r["pair"] + "\n" for r in kept)
    record = dict(
        roster=ROSTER,
        selection=digest(membership.encode()),
        count=len(kept),
        skipped=dict(skip),
        families=len({r["family"] for r in kept}),
        sample=sha(root / "train.seal"),
        source=spec,
        provider=sha(Path(__file__)),
    )
    return arrays, order, prior, kept, membership, record


def fit_one(data, order, initial, common, parts, refit, steps):
    old = tuple(initial.weights) if refit else ()
    new = names(parts)
    keys = (*old, *new)
    if not keys or len(keys) + 88 > 999:
        raise ValueError("Unexpected equation width")
    columns = (0, *(order.index(k) for k in keys))
    x = data["x"].reshape(-1, len(order))
    design = np.take(x, columns, axis=1)
    scale = np.maximum(
        0.012,
        np.sqrt(
            np.einsum("ij,ij->j", design, design, dtype=np.float64)
            / common["mask"].sum()
        ),
    )
    scale[0] = 1.0
    design /= scale
    # Offset weight stays at 1. Optimize deviations from the reference
    # equation. A zero vector reproduces the release exactly at prediction.
    prior = np.r_[1.0, np.zeros(len(keys))]
    loss = partial(voted, x=design, prior=prior, **common)
    before = loss(prior)[0]
    box = [(1.0, 1.0)]
    for k, s, (lo, hi) in zip(keys, scale[1:], bounds(keys), strict=True):
        center = initial.weights.get(k, 0.0)
        box.append(
            (
                None if lo is None else (lo - center) * s,
                None if hi is None else (hi - center) * s,
            )
        )
    result = minimize(
        loss,
        prior,
        jac=True,
        method="L-BFGS-B",
        bounds=box,
        options=dict(maxiter=steps, maxcor=12, ftol=1e-8, gtol=1e-5),
    )
    if (
        not np.isfinite(result.fun)
        or not np.isfinite(result.x).all()
        or result.status not in (0, 1)
        or result.fun > before + 1.0e-7
    ):
        raise ValueError(str(result.message))
    coef = result.x[1:] / scale[1:]
    return dict(
        groups=parts,
        refit=refit,
        parameters=498 + len(new),
        deltas=dict(zip(keys, coef.tolist(), strict=True)),
        start=before,
        loss=float(result.fun),
        steps=result.nit,
        converged=bool(result.success),
        message=str(result.message),
    )


def run(a):
    data, order, initial, rows, membership, spec = matrix(
        a.root, a.weights, limit=a.limit
    )
    logp, influence, mask = target(data["y"], [r["family"] for r in rows], 0.45, 1.6)
    common = dict(
        kernel=data["kernel"],
        duplicates=data["duplicate"],
        mask=mask,
        influence=influence,
        logp=logp,
        rule=rule("mode"),
        marginal=MARGIN,
        targets=pennant(data["y"], data["kernel"]),
        ridge=RIDGE,
    )
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "membership.txt").write_text(membership)
    results = {}
    with threadpool_limits(a.threads):
        for label, (refit, parts) in FITS.items():
            start = perf_counter()
            model = fit_one(data, order, initial, common, parts, refit, a.steps)
            model["seconds"] = perf_counter() - start
            print(
                label,
                model["parameters"],
                model["steps"],
                model["start"],
                model["loss"],
                round(model["seconds"], 1),
                flush=True,
            )
            results[label] = model
            (a.output / (label + ".json")).write_text(
                json.dumps(model, allow_nan=False, indent=2) + "\n"
            )
    if np.ptp([v["start"] for v in results.values()]) > 1e-6:
        raise ValueError("Different controls at the start of the fits")
    summary = dict(spec=spec, ridge=RIDGE, margin=MARGIN, models=results)
    path = a.output / "models.json"
    path.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    (a.output / "seal.sha").write_text(
        sha(path)
        + "  models.json\n"
        + sha(a.output / "membership.txt")
        + "  membership.txt\n"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("root", "weights", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
