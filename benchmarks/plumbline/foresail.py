"""Fit the five continuous pose-voting settings while leaving the energy fixed.

The sixth setting, the number of participants, stays at 128. Candidate poses
and the fitted energy are identical for each comparison. We retain even those
validation cases with no good candidate. All distances stay in the protein
frame and allow permutations of equivalent ligand atoms.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_expit, logsumexp
from threadpoolctl import threadpool_limits

from docking.plumbline.basins import Basins, Rule
from docking.plumbline.model import Score
from docking.plumbline.rank import RULES
from .extend import read_graph, specification
from .generate import roster, ROSTER
from .validate import read, metric


def profile(rule):
    return np.array(
        [rule.width, rule.temperature, rule.attenuation, rule.fraction, rule.duplicate]
    )


def landscape(z, values, squared):
    """Compute votes and their exact gradient in the original five settings."""
    w, t, a, f, h = z
    valid = np.isfinite(values)
    distance = squared
    raw = np.where(valid, values, 0.0)
    scaled = raw / t
    # Padding has no crowding, probability or influence.
    crowd = np.exp((-0.5 / h**2) * distance) * valid[:, None, :]
    total = np.maximum(1.0, crowd.sum(2)).astype(float)
    log_crowd = np.log(total)
    d_h = (crowd * distance).sum(2) / total / h**3
    mass = np.exp(scaled - a * log_crowd) * valid
    k = np.exp((-0.5 / w**2) * distance)

    def response(kernel, weight):
        return np.einsum("bij,bj->bi", kernel, weight.astype(kernel.dtype)).astype(
            float
        )

    norm = np.maximum(1e-30, response(k, mass))
    log_support = np.log(norm)
    predicted = (1.0 - f) * scaled + f * log_support
    scale = f / norm
    variations = (
        scale * response(k * distance, mass) / w**3,
        -((1.0 - f) * scaled + scale * response(k, mass * scaled)) / t,
        -scale * response(k, mass * log_crowd),
        log_support - scaled,
        -a * scale * response(k, mass * d_h),
    )
    return np.where(valid, predicted, -np.inf), variations


def loss(z, examples, sharpness, center, penalty, chunk=128):
    """Maximize the soft probability of a good member of the top-scoring basin."""
    values, distances, log_target = examples
    objective = 0.0
    gradient = np.zeros(5)
    for i in range(0, len(values), chunk):
        batch = slice(i, i + chunk)
        votes, derivatives = landscape(z, values[batch], distances[batch])
        p = sharpness * votes
        q = p + log_target[batch]
        before = logsumexp(p, axis=1, keepdims=True)
        after = logsumexp(q, axis=1, keepdims=True)
        objective += np.sum(before - after)
        residual = sharpness * (np.exp(p - before) - np.exp(q - after))
        gradient += np.array([np.sum(residual * d) for d in derivatives])
    delta = z - center
    return (
        objective / len(values) + 0.5 * penalty * (delta @ delta),
        gradient / len(values) + penalty * delta,
    )


def poses(row, *, root, spec, model, raw=False):
    result = read(root, row, spec)
    if result is None:
        return None
    terms, rmsd, _ = result
    graph = read_graph(root / "ligands" / (row["pair"].split("__")[0] + ".cif"))
    with np.load(root / "pools" / (row["pair"] + ".npz")) as pool:
        context = Basins(pool["poses_A"], model(terms), graph=graph, limit=128)
    if raw:
        return context, rmsd
    values = context.scores[context.ids]
    return (
        values - values.max(),
        context.distance2.astype(np.float32),
        rmsd[context.ids],
    )


def matrices(rows, load, workers):
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Only training examples may determine the voting settings")
    scores = np.full((len(rows), 128), -np.inf)
    labels = np.full_like(scores, -np.inf)
    d2 = np.zeros((*scores.shape, 128), dtype=np.float32)
    names = []
    with ProcessPoolExecutor(workers) as pool:
        for row, record in zip(rows, pool.map(load, rows, chunksize=4), strict=True):
            if record is None:
                continue
            x, dist, y = record
            if len(x) < 2 or np.ptp(y) < 0.25 or np.min(y) > 4:
                continue
            i = len(names)
            n = len(x)
            scores[i, :n] = x
            d2[i, :n, :n] = dist
            labels[i, :n] = log_expit(4.0 * (2.0 - y))
            names.append(row["pair"])
    if not names:
        raise ValueError("No training data")
    return (scores[: len(names)], d2[: len(names)], labels[: len(names)]), names


def estimate(examples, sharpness, penalty):
    center = profile(RULES["mode"])
    solution = minimize(
        loss,
        center,
        args=(examples, sharpness, center, penalty),
        method="L-BFGS-B",
        jac=True,
        bounds=((0.5, 2.75), (0.35, 3.0), (0.0, 1.0), (0.0, 1.0), (0.25, 1.6)),
        options=dict(maxiter=40, ftol=1e-7, gtol=1e-5),
    )
    if solution.status not in (0, 1) or not np.isfinite(solution.fun):
        raise ValueError(solution.message)
    return Rule(*map(float, solution.x)), float(solution.fun)


def inspect(row, *, load, rules):
    if row["split"] != "valid":
        raise ValueError("A training example entered validation")
    record = load(row, raw=True)
    if record is None:
        return row, None
    # Use the inference implementation for validation and preserve its tie rule.
    bank, y = record
    votes = {
        key: float(y[bank.free_energy(rule).argmax()]) for key, rule in rules.items()
    }
    return row, votes


def main(args):
    model = Score.load(args.model)
    config = json.loads(args.model.with_suffix(".run.json").read_text())
    spec = specification(args.root, tuple(config["additions"]))
    worker = partial(poses, root=args.root, model=model, spec=spec)
    train = [r for r in roster()[: args.limit] if r["split"] == "train"]
    with threadpool_limits(1):
        examples, keys = matrices(train, worker, args.workers)
        print("Prepared", len(keys), flush=True)
        rules = {"mode": RULES["mode"], "medoid": RULES["medoid"]}
        for tag, sharpness in (("soft", 1.0), ("decisive", 3.0), ("sharp", 6.0)):
            rules[tag], value = estimate(examples, sharpness, 0.01)
            print(tag, value, rules[tag], flush=True)
    identity = dict(
        train=len(keys),
        roster=ROSTER,
        limit=args.limit,
        keys=sha256("\n".join(keys).encode()).hexdigest(),
        energy=sha256(args.model.read_bytes()).hexdigest(),
        rules={name: asdict(rule) for name, rule in rules.items()},
    )
    archive = args.out.with_suffix(".rules.json")
    with archive.open("x") as stream:
        json.dump(identity, stream, indent=2, allow_nan=False)
    del examples
    selected = partial(inspect, load=worker, rules=rules)
    valid = [r for r in roster()[: args.end] if r["split"] == "valid"]
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(selected, valid, chunksize=4))
    report = metric(records, rules)
    print("First poses within 2 A", report["all"]["scores"], flush=True)
    with args.out.open("x") as stream:
        json.dump(
            dict(rows=records, geometry=report, fit=identity), stream, allow_nan=False
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=10000)
    p.add_argument("--end", type=int, default=44628)
    main(p.parse_args())
