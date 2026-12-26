"""Learn a restoring contact field near the experimental pose.

All variants export the same 68 coefficients and run the same constrained
force update. Only the external training examples and their relative weights
change. Validation locks the ranking before evaluating any corrections.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from rdkit import RDLogger

from benchmarks.box.graph_data import matched_errors, symmetries
from benchmarks.box.plan import random_key
from benchmarks.cpu.frontier.generate_sieve import label_rmsd
from docking.plumbline.basins import Basins
from docking.plumbline.engine import BINARY
from docking.plumbline.halyard import advance
from docking.plumbline.leeway import Leeway, NAMES, field
from docking.plumbline.model import Score
from docking.plumbline.rank import expanded, parameter_count, rule
from docking.plumbline.spindrift import move
from docking.refine import physics, shearwater
from docking.refine.rigid._native import library
from .backstay import SEARCH, reference, request, settings, signature
from .forces import examples, projected_forces
from .generate import ROSTER, roster
from .validate import metric

FIELDS = ("pendulum", "binnacle", "sextant", "astrolabe")
RIDGE = 0.05


def perturbations(graph, ref, key):
    """Pairs of opposite translations, rotations and torsional displacements.

    Scale each trial by its linearized displacement. Applying a finite rotation
    to the molecule preserves its bonds and ring geometry.
    """
    axes = shearwater.joints(graph)
    rng = np.random.default_rng(random_key("astrolabe/" + key))
    radii = np.array([0.25, 0.5, 1.0, 1.5] * 2)
    x = np.broadcast_to(ref, (len(radii), len(ref), 3))
    jac = shearwater.frame(x, axes)
    step = rng.normal(size=(len(x), jac.shape[-1]))
    step[:, 3:6] *= 0.30
    step[:, 6:] *= 0.25
    motion = np.einsum("bij,bj->bi", jac, step)
    amplitude = np.linalg.norm(motion, axis=1) / np.sqrt(len(ref))
    step *= (radii / np.maximum(1e-9, amplitude))[:, None]
    np.clip(step[:, 6:], -0.35, 0.35, out=step[:, 6:])
    return np.concatenate([shearwater.apply(x, axes, sign * step) for sign in (1, -1)])


def gram(design, residual, weights=None):
    """Statistics for projected displacement error, normalized per complex."""
    n, atoms, dims = residual.shape
    if not n or dims != 3 or design.shape != (n, 3 * atoms, len(NAMES)):
        raise ValueError("Invalid force basis")
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    if w.shape != (n,) or not np.isfinite(w).all() or w.min() < 0 or w.sum() <= 0:
        raise ValueError("Invalid force weights")
    a = np.concatenate([design, residual.reshape(n, -1, 1)], axis=2)
    a *= np.sqrt(w / (w.sum() * atoms))[:, None, None]
    a = a.reshape(-1, a.shape[-1])
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite force data")
    return a.T @ a


def statistics(case, atoms, x, ref, perms, key, prior):
    """Compare ordinary, proximity, residual and equilibrium supervision."""
    first = advance(case.graph, atoms, case.center, prior, steps=1, flexible=True)
    offsets = perturbations(case.graph, ref, key)
    joined = np.concatenate([x, first, offsets, ref[None]])
    encoded = atoms.with_poses(joined)
    features = projected_forces(case.graph, joined, field(encoded, case.center))
    n = len(x)
    observed = joined[: 2 * n]
    _, delta = matched_errors(observed, ref, perms, vectors=True)
    rms2 = np.square(delta).sum(2).mean(1)
    close = 1.0 / (1.0 + rms2)
    raw = gram(features[:n], delta[:n])
    weighted = gram(features[:n], delta[:n], close[:n])
    both = gram(features[: 2 * n], delta, close)
    # Differences at matched opposite perturbations remove a constant local
    # force bias. The separate stationary point penalizes bias at the origin.
    pos, neg = np.split(offsets, 2)
    up, down = np.split(features[2 * n : -1], 2)
    restoring = gram((up - down) * 0.5, (neg - pos) * 0.5)
    zero = gram(features[-1:], np.zeros_like(ref[None]))
    return {
        "pendulum": (raw, n),
        "binnacle": (weighted, n),
        "sextant": (both, 2 * n),
        "astrolabe": ((2 * both + restoring + zero) / 4, 2 * n + len(offsets) + 1),
    }


def sample(row, *, root, corpus, prior):
    if row["split"] != "train":
        raise ValueError("Only external training rows may enter a force fit")
    key = row["pair"]
    source = root / "candidates" / (key + ".npz")
    if not source.exists():
        return None
    with np.load(source) as z:
        if str(z["pair"]) != key or "xyz" not in z:
            raise ValueError("Expected candidates with retained coordinates")
        labels = z["labels"][0]
        # The cache is in descending order of the pose score.
        ids = examples(key, labels, np.arange(len(labels)))
        if not len(ids):
            return None
        x = z["xyz"][ids].astype(float)
    case, original = request(row, corpus, root)
    ref = reference(row, original, corpus)
    if not np.allclose(label_rmsd(x, ref, original), labels[ids], atol=1e-4):
        raise ValueError("Wrong frame or atom order for cached force examples")
    atoms = physics.encode(case.receptor, case.ligand, case.names, x, native=library())
    perms = symmetries(corpus, key.split("__")[0])
    return key, statistics(case, atoms, x, ref, perms, key, prior)


def fit(args):
    cached = json.loads((args.root / "setup.json").read_bytes())
    if cached != settings(args.energy, args.prior, articulated="vang" in cached):
        raise ValueError("Candidate registration changed")
    if not 1 <= args.limit <= len(roster()):
        raise ValueError("Training prefix outside the roster")
    rows = [r for r in roster()[: args.limit] if r["split"] == "train"]
    job = partial(
        sample, root=args.root, corpus=args.corpus, prior=Leeway.load(args.prior)
    )
    sums = {k: np.zeros((len(NAMES) + 1,) * 2) for k in FIELDS}
    counts = dict.fromkeys(FIELDS, 0)
    keys = []
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(job, rows, chunksize=3), 1):
            if record is not None:
                key, data = record
                if key != rows[i - 1]["pair"] or set(data) != set(FIELDS):
                    raise ValueError("Unexpected training assignment")
                keys.append(key)
                for tag, (matrix, count) in data.items():
                    sums[tag] += matrix
                    counts[tag] += count
            if i <= 3 or i == len(rows) or i % 250 == 0:
                print(i, len(keys), round(perf_counter() - start, 1), flush=True)
    if not keys or len(keys) < 0.5 * len(rows):
        raise ValueError("Too few eligible training observations")
    if len(keys) != len(set(keys)):
        raise ValueError("Repeated training key")
    args.out.mkdir(parents=True, exist_ok=False)
    members = set(keys)
    (args.out / "membership.txt").write_text(
        "".join("1" if row["pair"] in members else "0" for row in rows) + "\n"
    )
    for tag, matrix in sums.items():
        covariance = matrix[:-1, :-1] / len(keys)
        penalty = RIDGE * np.maximum(0.0025, np.diag(covariance))
        weights = np.linalg.solve(
            covariance + np.diag(penalty), matrix[:-1, -1] / len(keys)
        )
        fitted = Leeway(dict(zip(NAMES, weights.tolist(), strict=True)))
        fitted.save(args.out / (tag + ".json"))
        record = dict(
            roster=ROSTER,
            limit=args.limit,
            train=len(keys),
            parameters=len(weights),
            projection="flexible",
            field=tag,
            poses=counts[tag],
            ridge=RIDGE,
            prior=signature(args.prior),
            energy=signature(args.energy),
            selection=sha256("\n".join(keys).encode()).hexdigest(),
        )
        (args.out / (tag + ".run.json")).write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        print(tag, len(keys), counts[tag], record["selection"])


def correct(case, pool, energy, forces):
    """Choose a single pose once. Compare displacements without changing rank."""
    xyz = pool["poses_A"]
    terms = expanded(case.features(pool, energy), energy, case.graph, pool)
    scores = energy(terms)
    policy = rule("mode")
    bank = Basins(xyz, scores, graph=case.graph, limit=policy.limit)
    picked = int(bank.free_energy(policy).argmax())
    where = int(np.flatnonzero(bank.ids == picked)[0])
    x = xyz[bank.ids].astype(float)
    votes = scores[bank.ids]
    atoms = physics.encode(case.receptor, case.ligand, case.names, x, native=library())
    choices = dict(raw=x[where], average=move(case.graph, x, votes, where))
    for name, force in forces.items():
        for steps in (1, 2):
            y = advance(
                case.graph, atoms, case.center, force, flexible=True, steps=steps
            )
            choices[f"{name}/{steps}"] = y[where]
            choices[f"{name}/{steps}/average"] = move(case.graph, y, votes, where)
    return choices


def check(row, *, root, corpus, energy, forces):
    if row["split"] != "valid":
        raise ValueError("Only validation rows allowed")
    try:
        case, original = request(row, corpus, root)
        pool = case.search(**SEARCH)
        choices = correct(case, pool, energy, forces)
    except (OSError, RuntimeError, ValueError) as exc:
        return row, None, str(exc)
    # The reference is first consulted after the coordinates of every variant
    # are final and all of them have used the very same top-ranked candidate.
    ref = reference(row, original, corpus)
    rmsd = label_rmsd(np.stack(list(choices.values())), ref, original)
    return row, dict(zip(choices, rmsd.tolist(), strict=True)), None


def validate(args):
    energy = Score.load(args.energy)
    force = Leeway.load(args.prior)
    parameter_count(energy, force=force, basin="mode", drift=True)
    forces = {"leeway": force}
    for tag in FIELDS:
        forces[tag] = Leeway.load(args.models / (tag + ".json"))
    if args.count <= 0 or args.offset < 0:
        raise ValueError("Invalid validation request")
    rows = [r for r in roster()[args.offset :] if r["split"] == "valid"][: args.count]
    if len(rows) != args.count:
        raise ValueError("Insufficient validation cases")
    operation = partial(
        check, root=args.root, corpus=args.corpus, energy=energy, forces=forces
    )
    results = []
    start = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (row, scores, error) in enumerate(pool.map(operation, rows), 1):
            results.append([row, scores])
            if error:
                print("miss", row["pair"], error, flush=True)
            if i <= 3 or i == len(rows) or i % 100 == 0:
                print(i, round(perf_counter() - start, 1), flush=True)
    methods = next(s for r, s in results if s)
    report = dict(
        rows=results,
        geometry=metric(results, methods),
        energy=signature(args.energy),
        force=signature(args.prior),
        search=SEARCH,
        offset=args.offset,
        binary=signature(BINARY),
        models={tag: signature(args.models / (tag + ".json")) for tag in FIELDS},
    )
    if report["geometry"]["all"]["missing"] > max(2, 0.02 * len(rows)):
        raise ValueError("Too many failed validation rows")
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False)
        stream.write("\n")
    for name, stats in report["geometry"]["all"]["scores"].items():
        print(name, stats["correct"], stats["sub1"], stats["per_protein"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name, fn in (("fit", fit), ("validate", validate)):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        q.add_argument("root", type=Path)
        q.add_argument("corpus", type=Path)
        q.add_argument("energy", type=Path)
        q.add_argument("prior", type=Path)
        if name == "fit":
            q.add_argument("--limit", type=int, default=10000)
        else:
            q.add_argument("models", type=Path)
            q.add_argument("--offset", type=int, default=10000)
            q.add_argument("--count", type=int, default=1600)
        q.add_argument("out", type=Path)
        q.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    args.fn(args)
