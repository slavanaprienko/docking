"""Fit a compact analytical score by conditional likelihood within each query.

Scale factors used for the optimiser are folded into the exported coefficients.
There is no fitted intercept, input normalizer, tree or pose embedding at runtime.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from benchmarks.box.plan import random_key
from docking.plumbline.basis import Terms
from docking.plumbline.laws import BASE_FAMILIES, FAMILIES, project
from docking.plumbline.model import Score
from .generate import roster, ROSTER
from .extend import combine, specification


def bounds(names):
    """The score is maximised. Fix the direction of unambiguous penalties."""

    def bound(name):
        if name.startswith(("native.", "box.")) or name.endswith(
            (
                ".soft_overlap",
                ".overlap",
                ".soft_overlap_A2",
                ".max_vdw_overlap_A",
                ".severe_overlap_count",
                ".same_charge_contact_mass",
                ".buried_unsatisfied",
                ".buried_charge",
                ".buried_overlap",
                ".internal_overlap",
                ".donor_conflict",
                ".acceptor_conflict",
                ".uncompensated_polar_occlusion_mass",
                ".screened_pairs",
                ".peak",
                ".repulsion",
            )
        ):
            if name == "box.central":
                return (0.0, None)
            return (None, 0.0)
        if name.endswith(
            (
                ".unique_hbond",
                ".buried_hbond",
                ".available_buried_receptor_polar_max",
                ".salt_contact_max",
                ".hydrophobic_enclosure",
                ".metal_coordination_max",
                ".aromatic_ring_face_max",
                ".aromatic_ring_edge_max",
            )
        ):
            return (0.0, None)
        return (None, None)

    return [bound(k) for k in names]


def subset(pair, x, rmsd, count, prior=None):
    """Retain the most competitive poses exactly. Estimate the rest uniformly.

    The sampled tail represents all remaining poses in both partition sums.
    Without this correction, oversampling the best native poses falsely teaches
    the fit to discount the search energy. Validation uses every candidate.
    """
    if count < 8:
        raise ValueError("Use at least eight training poses per list")
    n = len(x)
    if n <= count:
        return np.arange(n), np.zeros(n)
    rng = np.random.default_rng(random_key("plumbline/" + pair))
    aligned = np.argsort(rmsd, kind="stable")[: count // 6]
    low = np.argsort(x[:, 0], kind="stable")[: count // 4]
    if prior is not None:
        low = np.r_[low, np.argsort(-prior, kind="stable")[: count // 4]]
    head = np.unique(np.r_[aligned, low])
    remaining = np.setdiff1d(np.arange(n), head, assume_unique=True)
    tail = rng.choice(remaining, size=count - len(head), replace=False)
    weight = np.zeros(count)
    weight[len(head) :] = np.log(len(remaining) / len(tail))
    return np.r_[head, tail], weight


@dataclass
class Batch:
    x: np.ndarray
    rmsd: np.ndarray
    log_mass: np.ndarray
    names: tuple[str, ...]
    rows: list
    skip: dict

    def __len__(self):
        return len(self.rows)


def read_case(row, *, directory, spec, count, prior):
    path = directory / (row["pair"] + ".npz")
    if not path.is_file():
        return "absent"
    if row["split"] != "train":
        raise ValueError("Non-training pair presented to optimiser")
    with np.load(path) as z:
        if str(z["signature"]) != spec["signature"]:
            raise ValueError("Term order changed")
        rmsd = z["rmsd"]
        if len(rmsd) < 2 or rmsd.min() > 4.0 or np.ptp(rmsd) < 0.25:
            return "uninformative"
        x = z["x"]
        if prior is None:
            chosen, log_mass = subset(row["pair"], x, rmsd, count)
            matrix = combine(x, spec, row["pair"], chosen)
        else:
            # Full contact matrices can occupy multiple MB per training pair.
            # Read them once and release the unused rows before queuing a case.
            all_terms = combine(x, spec, row["pair"])
            extra = prior(Terms(spec["names"], all_terms))
            chosen, log_mass = subset(row["pair"], x, rmsd, count, extra)
            matrix = all_terms[chosen]
        return matrix, rmsd[chosen], log_mass


def data(root, end, count, workers=1, prior=None, sets=()):
    spec = specification(root, tuple(sets))
    names = spec["names"]
    rows = [r for r in roster()[:end] if r["split"] == "train"]
    x = np.zeros((len(rows), count, len(names)), dtype=np.float32)
    y = np.full((len(rows), count), np.inf, dtype=np.float32)
    log_mass = np.zeros(y.shape, dtype=float)
    job = partial(read_case, directory=root / "features", spec=spec, count=count, prior=prior)
    skipped, seen = Counter(), []
    with ThreadPoolExecutor(workers) as pool:
        # Bound outstanding read buffers even with a slow first example.
        for start in range(0, len(rows), 512):
            block = rows[start : start + 512]
            for row, item in zip(block, pool.map(job, block), strict=True):
                if isinstance(item, str):
                    skipped[item] += 1
                    continue
                a, b, m = item
                log_mass[len(seen), : len(m)] = m
                x[len(seen), : len(a)] = a
                y[len(seen), : len(b)] = b
                seen.append(row)
    if not seen:
        raise ValueError("No usable training queries")
    return Batch(x[: len(seen)], y[: len(seen)], log_mass[: len(seen)], names, seen, dict(skipped))


def target(rmsd, families, balance, width):
    """Smooth preference for recovery within 2 Å, normalised per query."""
    distance = np.minimum(rmsd.astype(float), 12.0)
    logits = -0.5 * (distance / width) ** 2 - np.logaddexp(0.0, 4.0 * (distance - 2.0))
    mask = np.isfinite(rmsd)
    logits[~mask] = -np.inf
    logp = logits - logsumexp(logits, axis=1, keepdims=True)
    counts = Counter(families)
    influence = np.array([max(1.0, counts[f] / 20.0) ** (-balance) for f in families])
    influence *= np.clip(1.0 - (distance.min(1) - 2.0) / 2.5, 0.1, 1.0)
    influence /= influence.sum()
    return logp, influence, mask


def objective(z, *, x, logp, influence, mask, ridge, marginal, log_mass):
    """Conditional log loss mixed with negative log probability of a good pose."""
    k = len(influence)
    scores = (x @ z.astype(x.dtype)).reshape(k, -1).astype(float)
    scores[~mask] = -np.inf
    weighted = scores + log_mass
    normal = logsumexp(weighted, axis=1)
    label = logp + log_mass
    truth = np.exp(label - logsumexp(label, axis=1, keepdims=True))
    cross = normal - np.sum(truth * np.where(mask, scores, 0.0), axis=1)
    gradient = np.exp(weighted - normal[:, None]) - truth
    if marginal:
        # Reward a basin with at least one accurate mode, rather than forcing
        # all its close, almost duplicate poses to have the same score.
        joint = weighted + logp
        lse = logsumexp(joint, axis=1)
        cross += marginal * (normal - lse - cross)
        gradient += marginal * (truth - np.exp(joint - lse[:, None]))
    cost = influence @ cross + 0.5 * ridge * (z @ z)
    dx = (gradient * influence[:, None]).ravel().astype(x.dtype)
    return cost, (x.T @ dx).astype(float) + ridge * z


def fit(
    batch, kind, *, ridge, balance, width, marginal, use_box, steps, constrained=True, consume=False
):
    if not 0 <= marginal < 1 or ridge <= 0 or width <= 0:
        raise ValueError("Invalid optimisation settings")
    start = time.monotonic()
    cases, count, d = batch.x.shape
    terms = project(Terms(batch.names, batch.x.reshape(-1, d)), kind, use_box)
    logp, influence, mask = target(batch.rmsd, [r["family"] for r in batch.rows], balance, width)
    # Differences remove per-query intercepts. The unit floor prevents rare
    # atom pairs with negligible variance from receiving extreme coefficients.
    x = np.require(terms.matrix, dtype=np.float32, requirements=["C", "W"])
    if not consume and np.shares_memory(x, batch.x):
        x = x.copy()
    cube = x.reshape(cases, count, -1)
    for i in range(0, cases, 256):
        values = cube[i : i + 256]
        real = mask[i : i + 256]
        values -= values.mean(1, keepdims=True, where=real[..., None])
        values[~real] = 0.0
    sd = np.sqrt(np.einsum("ij,ij->j", x, x, dtype=np.float64) / mask.sum())
    scale = np.maximum(sd, 0.012)
    x /= scale
    loss = partial(
        objective, x=x, logp=logp, influence=influence, mask=mask, ridge=ridge, log_mass=batch.log_mass
    )
    initial = np.zeros(x.shape[1])
    limits = bounds(terms.names) if constrained else None
    stages = []
    for mixture in [0.0, marginal] if marginal else [0.0]:
        fn = partial(loss, marginal=mixture)
        res = minimize(
            fn,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=limits,
            options=dict(ftol=1.0e-8, gtol=1.0e-5, maxiter=steps, maxcor=15),
        )
        if not np.isfinite(res.fun) or not np.isfinite(res.x).all() or res.status not in (0, 1):
            raise ValueError(res.message)
        stages.append(
            dict(marginal=mixture, cost=float(res.fun), steps=res.nit, message=str(res.message))
        )
        initial = res.x
    model = Score(kind, use_box, dict(zip(terms.names, (initial / scale).tolist(), strict=True)))
    return model, dict(seconds=time.monotonic() - start, stages=stages, parameters=len(model.weights))


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    init = time.monotonic()
    data0 = data(
        args.root,
        args.limit,
        args.count,
        args.workers,
        Score.load(args.prior) if args.prior else None,
        args.add,
    )
    print("Read", len(data0), data0.skip, round(time.monotonic() - init, 1), flush=True)
    report = dict(
        registered=ROSTER,
        hard_negative_prior=sha256(args.prior.read_bytes()).hexdigest() if args.prior else None,
        limit=args.limit,
        additions=args.add,
        train=len(data0),
        skipped=data0.skip,
        families=len({r["family"] for r in data0.rows}),
        selection=sha256("\n".join(r["pair"] for r in data0.rows).encode()).hexdigest(),
    )
    with threadpool_limits(args.threads):
        for kind in args.kinds:
            options = dict(
                ridge=args.ridge,
                balance=args.balance,
                width=args.width,
                marginal=args.marginal,
                steps=args.steps,
                use_box=not args.no_box,
                constrained=not args.free,
            )
            model, stats = fit(data0, kind, consume=len(args.kinds) == 1, **options)
            model.save(args.output / (kind + ".json"))
            (args.output / (kind + ".run.json")).write_text(
                json.dumps(dict(**report, **stats, count=args.count, options=options), indent=2) + "\n"
            )
            print(kind, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int)
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--kinds", nargs="+", choices=FAMILIES, default=BASE_FAMILIES)
    p.add_argument("--no-box", action="store_true")
    p.add_argument("--free", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--prior", type=Path)
    p.add_argument("--add", nargs="+", default=[])
    p.add_argument("--balance", type=float, default=0.45)
    p.add_argument("--width", type=float, default=1.6)
    p.add_argument("--marginal", type=float, default=0.55)
    p.add_argument("--ridge", type=float, default=0.012)
    p.add_argument("--steps", type=int, default=95)
    main(p.parse_args())
