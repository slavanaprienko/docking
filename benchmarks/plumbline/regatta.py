"""Regatta refits one analytical potential through the neighborhood-voting rule.

The input potential nominates poses on training examples. Their contact forces
supply candidate displacements. Differentiate the probability of selecting a
good corrected pose through the actual symmetry-aware vote. At inference the
new coefficients fully replace the starting vector.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits

from benchmarks.cpu.frontier.generate_sieve import label_rmsd
from docking.plumbline.basins import Basins
from docking.plumbline.halyard import advance
from docking.plumbline.leeway import Leeway
from docking.plumbline.model import Score
from docking.plumbline.rank import RULES, parameter_count
from .extend import specification, read_graph
from .fit import bounds, target
from .forces import inputs
from .generate import roster, ROSTER
from .validate import read


def sample(row, *, root, corpus, model, force, spec, rule):
    if row["split"] != "train":
        raise ValueError("Only training rows may enter the voting fit")
    data = read(root, row, spec)
    if data is None:
        return None
    terms, raw, _ = data
    values = model(terms)
    key = row["pair"]
    graph = read_graph(root / "ligands" / (key.split("__")[0] + ".cif"))
    with np.load(root / "pools" / (key + ".npz")) as pool:
        neighborhood = Basins(pool["poses_A"], values, graph=graph, limit=rule.limit)
        selected = neighborhood.ids
        if len(selected) < 2 or raw[selected].min() > 4.0:
            return None
        original, atoms, reference = inputs(root, corpus, key, pool, selected)
        positions = advance(graph, atoms, pool["box"][0], force, steps=2, flexible=True)
        y = label_rmsd(positions, reference, original)
    if np.ptp(y) < 0.25 or y.min() > 4.0:
        return None
    d2 = neighborhood.distance2
    kernel = np.exp(-0.5 * d2 / rule.width**2)
    duplicates = np.exp(-0.5 * d2 / rule.duplicate**2).sum(0) ** rule.attenuation
    return row, terms.matrix[selected], y, kernel.astype(np.float32), duplicates


def pennant(errors, kernel):
    """Reweight candidate frequency so that dense copies cannot win on count alone."""
    y = np.asarray(errors)
    good, bad = y <= 2.0, (y > 2.0) & np.isfinite(y)
    if not (good.any(1) & bad.any(1)).all():
        raise ValueError("Each training list must contain both a hit and a miss")
    log_density = np.log(np.maximum(1.0, kernel.sum(2).astype(float)))
    return np.where(good, -log_density, -np.inf), np.where(bad, -log_density, -np.inf)


def duel(score, targets):
    """Smooth the best correct and best incorrect scores at equal temperature."""
    positive, negative = targets
    sharpness = 3.0
    first = sharpness * score + positive
    second = sharpness * score + negative
    u, v = logsumexp(first, axis=1), logsumexp(second, axis=1)
    difference = 0.5 + (v - u) / sharpness
    gradient = expit(difference)[:, None] * (
        np.exp(second - v[:, None]) - np.exp(first - u[:, None])
    )
    return np.logaddexp(0.0, difference), gradient


@dataclass(frozen=True)
class Vernier:
    """Use finer tolerances where the same training list can support them.

    Each optional comparison receives a quarter of the margin loss. Its
    weight stays on the 2 Å comparison if no pose reaches that tolerance.
    The cohort, total weight per example and the prediction rule stay fixed.
    """

    primary: tuple
    closer: tuple

    @classmethod
    def prepare(cls, errors, kernel):
        y = np.asarray(errors)
        primary = pennant(y, kernel)
        density = np.maximum(*primary)
        closer = []
        for cutoff in (1.0, 1.5):
            rows = np.flatnonzero(y.min(axis=1) <= cutoff)
            if len(rows):
                hit = y[rows] <= cutoff
                positive = np.where(hit, density[rows], -np.inf)
                negative = np.where(hit, -np.inf, density[rows])
                closer.append((rows, (positive, negative)))
        return cls(primary, tuple(closer))

    def evaluate(self, score):
        value, gradient = duel(score, self.primary)
        loss = value.copy()
        derivative = gradient.copy()
        for rows, targets in self.closer:
            extra, change = duel(score[rows], targets)
            loss[rows] += 0.25 * (extra - value[rows])
            derivative[rows] += 0.25 * (change - gradient[rows])
        return loss, derivative


def voted(
    z,
    *,
    x,
    kernel,
    duplicates,
    mask,
    influence,
    logp,
    rule,
    marginal,
    prior,
    ridge,
    targets=None,
):
    """Full derivative of a weighted neighborhood count. Costs O(k²) per list."""
    logits = (x @ z.astype(x.dtype)).reshape(mask.shape).astype(
        float
    ) / rule.temperature
    logits[~mask] = -np.inf
    mass = np.exp(logits - logits.max(1, keepdims=True)) / duplicates
    support = np.einsum("bij,bj->bi", kernel, mass.astype(kernel.dtype)).astype(float)
    # Padded rows carry no votes. Valid rows include their own diagonal term.
    support[~mask] = 1.0
    h = np.maximum(support, 1.0e-26)
    f = rule.fraction
    score = (1.0 - f) * np.where(mask, logits, 0.0) + f * np.log(h)
    score[~mask] = -np.inf
    lse = logsumexp(score, axis=1)
    prediction = np.exp(score - lse[:, None])
    truth = np.exp(logp)
    cross = lse - np.sum(truth * np.where(mask, score, 0.0), axis=1)
    if targets is None:
        quality = logsumexp(score + logp, axis=1)
        recovery = lse - quality
        delta = prediction - np.exp(score + logp - quality[:, None])
    elif isinstance(targets, Vernier):
        recovery, delta = targets.evaluate(score)
    else:
        recovery, delta = duel(score, targets)
    cost = influence @ ((1.0 - marginal) * cross + marginal * recovery)
    error = (1.0 - marginal) * (prediction - truth) + marginal * delta
    incoming = np.einsum("bij,bi->bj", kernel, (error / h).astype(kernel.dtype))
    derivative = ((1.0 - f) * error + f * mass * incoming) / rule.temperature
    penalty = z - prior
    grad = x.T @ (derivative * influence[:, None]).ravel().astype(x.dtype)
    return cost + 0.5 * ridge * (penalty @ penalty), grad.astype(
        float
    ) + ridge * penalty


def train(args):
    initial = Score.load(args.model)
    force = Leeway.load(args.force)
    if (
        initial.family != "full"
        or not initial.use_box
        or args.ridge <= 0
        or not 0 <= args.marginal < 1
    ):
        raise ValueError("Expected a complete energy and positive regularization")
    total = parameter_count(initial, basin=args.basin, force=force)
    spec = specification(args.root, tuple(args.add))
    names = spec["names"]
    if set(initial.weights) != set(names):
        raise ValueError("Unexpected contact types")
    rule = RULES[args.basin]
    rows = [r for r in roster()[: args.limit] if r["split"] == "train"]
    job = partial(
        sample,
        root=args.root,
        corpus=args.corpus,
        model=initial,
        force=force,
        spec=spec,
        rule=rule,
    )
    return optimize(args, initial, total, rule, rows, job, names)


def optimize(args, initial, total, rule, rows, job, names, **metadata):
    if any(r["split"] != "train" for r in rows) or not rows:
        raise ValueError("Only registered training data may be optimized")
    if len(set(names)) != len(names) or set(initial.weights) != set(names):
        raise ValueError("Training terms do not match the starting score")
    if args.ridge <= 0 or not 0 <= args.marginal < 1 or not 0 < total < 1000:
        raise ValueError("Invalid penalty, loss mixture or parameter budget")
    precise = getattr(args, "vernier", False)
    margin = precise or getattr(args, "pennant", False)
    n, k, d = len(rows), rule.limit, len(names)
    x = np.zeros((n, k, d), dtype=np.float32)
    y = np.full((n, k), np.inf, dtype=np.float32)
    kernel = np.zeros((n, k, k), dtype=np.float32)
    duplicates = np.ones((n, k), float)
    eligible = []
    RDLogger.DisableLog("rdApp.*")
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(job, rows, chunksize=3), 1):
            if record is not None:
                row, matrix, errors, affinity, penalty = record
                if row != rows[i - 1] or row["split"] != "train":
                    raise ValueError("Training data order or split changed")
                if margin and (errors.min() > 2.0 or errors.max() <= 2.0):
                    continue
                j, m = len(eligible), len(errors)
                x[j, :m] = matrix - matrix.mean(0, keepdims=True)
                y[j, :m] = errors
                kernel[j, :m, :m] = affinity
                duplicates[j, :m] = penalty
                eligible.append(row)
            if i <= 3 or i % 250 == 0 or i == len(rows):
                print(
                    "Prepared",
                    i,
                    len(eligible),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
    j = len(eligible)
    if not j:
        raise ValueError("No usable training pairs")
    logp, influence, mask = target(y[:j], [r["family"] for r in eligible], 0.45, 1.6)
    design = x[:j].reshape(-1, d)
    scale = np.maximum(
        0.012,
        np.sqrt(np.einsum("ij,ij->j", design, design, dtype=np.float64) / mask.sum()),
    )
    design /= scale
    prior = scale * np.array([initial.weights[n] for n in names])
    objective = Vernier.prepare if precise else pennant
    loss = partial(
        voted,
        x=design,
        kernel=kernel[:j],
        targets=objective(y[:j], kernel[:j]) if margin else None,
        duplicates=duplicates[:j],
        mask=mask,
        influence=influence,
        logp=logp,
        rule=rule,
        marginal=args.marginal,
        prior=prior,
        ridge=args.ridge,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(args.threads):
        baseline = loss(prior)[0]
        result = minimize(
            loss,
            prior,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds(names),
            options=dict(maxiter=args.steps, maxcor=15, ftol=1.0e-8, gtol=1.0e-5),
        )
    if (
        not np.isfinite(result.fun)
        or not np.isfinite(result.x).all()
        or result.status not in (0, 1)
    ):
        raise ValueError(result.message)
    model = Score(
        "full", True, dict(zip(names, (result.x / scale).tolist(), strict=True))
    )
    model.save(args.out / "full.json")
    receipt = dict(
        registered=ROSTER,
        limit=args.limit,
        train=j,
        poses=int(mask.sum()),
        parameters=d,
        total_parameters=total,
        selection=sha256("\n".join(r["pair"] for r in eligible).encode()).hexdigest(),
        additions=args.add,
        prior=sha256(args.model.read_bytes()).hexdigest(),
        forces=sha256(args.force.read_bytes()).hexdigest(),
        rule=vars(rule),
        ridge=args.ridge,
        marginal=args.marginal,
        steps=result.nit,
        criterion=("vernier" if precise else "pennant") if margin else "vote_after_two_flexible_updates",
        initial_loss=float(baseline),
        loss=float(result.fun),
        stop=str(result.message),
        **metadata,
    )
    (args.out / "full.run.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Fitted",
        j,
        result.nit,
        baseline,
        result.fun,
        round(perf_counter() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("force", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--add", nargs="+", default=["wake", "caravel"])
    p.add_argument("--basin", choices=tuple(RULES), default="mode")
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--ridge", type=float, default=0.075)
    p.add_argument("--marginal", type=float, default=0.70)
    train(p.parse_args())
