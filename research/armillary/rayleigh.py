"""Shared linear pose scores for unshifted and rescored orientations."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import logsumexp

from research.tributary.kit import Training, write, sha, digest, load
from . import capsule, twilight, afterglow, pleiades
from .samples import require


KINDS = ("first", "flow", "plain", "space", "contact", "relative")
OBJECTIVES = ("soft", "balanced")
LIMITS = (5, 9)
BASE = 3553


def slots(name, n):
    require(name in KINDS and n in LIMITS, "Unknown joint score")
    return (
        np.r_[0:n]
        if name == "first"
        else (np.r_[9 : 9 + n] if name == "flow" else np.r_[0:n, 9 : 9 + n])
    )


def support(x, legal, relations, n, contacts):
    """Support from the other path, including similarity of contacted protein atoms."""
    d, r, c = relations.transpose(1, 0, 2, 3)
    cross = (np.arange(2 * n) < n)[:, None] != (np.arange(2 * n) < n)
    other = cross[None] & legal[:, None, :]
    leader = (np.arange(2 * n) % n == 0)[None, None, :] & other
    a = np.exp(-0.5 * d / 1.05**2)
    broad = np.exp(-0.5 * d / 1.8**2)
    fields = [a, broad]
    if contacts:
        fields.extend([r, c, c**2, c * r, c * broad])
    # Column 1 is the log spatial support. Unlike a fitted fallback it can
    # be calculated before a single decision is learned.
    z = np.where(other, x[:, None, :, 1], -np.inf)
    w = np.exp(z - logsumexp(z, axis=-1, keepdims=True))
    result = []
    for values in fields:
        q = values * other
        result.extend([q.max(2), (q * leader).sum(2), q.sum(2), (q * w).sum(2)])
    # Contact score, corrected energy, strain, and clearance of rival modes.
    nearby = w * broad
    for j in (1, 2, 3, 4, 8, 9, 10, 11, 12, 13):
        u = x[:, None, :, j] - x[:, :, None, j]
        result.extend([(u * nearby).sum(2), (u * leader * broad).sum(2)])
    return np.stack(result, axis=-1)


def features(x, legal, relations, name, n):
    """Common physical terms, optional separate origins, then cross-list support."""
    cols = slots(name, n)
    z = x[:, cols].astype(float, copy=True)
    ok = legal[:, cols]
    if name in ("first", "flow"):
        z -= z[:, :1].copy()
        return z, ok
    source = np.broadcast_to((np.arange(2 * n) >= n)[None, :, None], z.shape[:2] + (1,))
    parts = [z, source]
    if name != "plain":
        rel = relations[:, :, cols][:, :, :, cols].astype(float, copy=False)
        groups = support(z, ok, rel, n, name != "space")
        parts.extend([groups, groups * source])
        if name == "relative":
            # Keep direct information about each list leader even when
            # comparing candidates through within-list differences.
            lead = z[:, [0, n]]
            parts.append((lead[:, 1:2, :14] - lead[:, :1, :14]) * source)
            z[:, :n] -= lead[:, :1]
            z[:, n:] -= lead[:, 1:2]
    values = np.concatenate(parts, axis=2)
    values -= values[:, :1].copy()
    require(
        np.isfinite(values).all() and BASE + values.shape[2] <= 4096,
        "Unexpected decision width",
    )
    return values, ok


def targets(d, legal, distances, goal):
    """Fit a smooth correctness distribution. Relax label duplication in dense neighborhoods."""
    require(
        goal in OBJECTIVES and np.all(d[legal] >= 0) and np.isfinite(d).all(),
        "Invalid training target",
    )
    keep = (legal.sum(1) >= 2) & np.any((d < 3.5) & legal, axis=1)
    if goal == "soft":
        logp = -0.5 * (d / 1.15) ** 2
    else:
        density = (np.exp(-0.5 * distances / 0.85**2) * legal[:, None, :]).sum(2)
        # Concentrate most supervision around the 2 A criterion. Retain a
        # smooth preference for the closer fit when both placements pass.
        logp = (
            -np.logaddexp(0.0, (d - 2.0) / 0.35)
            - 0.125 * d * d
            - np.log(np.maximum(1.0, density))
        )
    q = np.where(legal, logp, -np.inf)[keep]
    return keep, q - logsumexp(q, axis=1, keepdims=True)


def indices(a, b):
    require(1 <= a <= 9 and 1 <= b <= 9, "Empty or oversized list")
    return np.r_[0:a, 9 : 9 + b]


@dataclass
class Pairs:
    x: np.ndarray
    legal: np.ndarray
    relations: np.ndarray
    distance: np.ndarray
    weight: np.ndarray
    train: list
    held: list
    ids: list


def collect(t, base, d, rows, final=False):
    size = len(rows)
    # A row for fold k is allowed at most once per case. All missing rows
    # remain illegal, including the chemistry purges.
    shape = (size * 5, 18)
    x = np.zeros((*shape, 358), float)
    legal = np.zeros(shape, bool)
    relations = np.zeros((size * 5, 3, 18, 18), "f")
    distance = np.full(shape, -1.0)
    weight = np.repeat([t.data.rows[k]["weight"] for k in t.ids], 5)
    for i, r in enumerate(rows):
        blob = capsule.get(base / "twilight", r)
        for k in r["views"]:
            j = 5 * i + k - 1
            name = str(k)
            data = blob[name + "x"]
            a = int(blob[name + "split"])
            ix = indices(a, len(data) - a)
            legal[j, ix] = True
            x[j, ix] = data
            relations[j][:, ix[:, None], ix] = blob[name + "pair"]
            dist = d[i, k - 1]
            allowed = (k == r["fold"]) == final
            require(
                int((dist >= 0).sum()) == (len(ix) if allowed else 0)
                and ((dist[: len(ix)] >= 0).all() if allowed else (dist < 0).all()),
                "Labels outside the permitted fold",
            )
            if allowed:
                distance[j, ix] = dist[: len(ix)]
    train = []
    held = []
    marked = {key: i for i, key in enumerate(t.ids)}
    for k, (fit, check) in enumerate(t.folds, 1):
        a = np.array([5 * marked[key] + k - 1 for key in fit])
        b = np.array([5 * marked[key] + k - 1 for key in check])
        require(
            np.all(legal[a, 0] & legal[a, 9])
            and np.all(legal[b, 0] & legal[b, 9])
            and np.all((distance[a, 0] >= 0) != final)
            and np.all((distance[b, 0] >= 0) == final),
            "Invalid fitting membership",
        )
        train.append(a)
        held.append(b)
    require(
        np.array_equal(np.sort(np.concatenate(held) // 5), np.arange(size)),
        "Missing held prediction",
    )
    return Pairs(x, legal, relations, distance, weight, train, held, t.ids)


def design(data, rows, name, n):
    return features(data.x[rows], data.legal[rows], data.relations[rows], name, n)


def fit(data, rows, name, n, goal):
    cols = slots(name, n)
    features_, legal = design(data, rows, name, n)
    dis = data.relations[rows, 0][:, cols][:, :, cols]
    keep, y = targets(data.distance[rows][:, cols], legal, dis, goal)
    weights = data.weight[rows][keep] ** (0.5 if goal == "balanced" else 0.0)
    beta, loss, steps = pleiades.solve(features_[keep], legal[keep], y, weights, False)
    return dict(
        beta=beta.tolist(),
        examples=int(keep.sum()),
        loss=loss,
        steps=steps,
        training=digest([data.ids[j // 5] for j in rows]),
    )


def predict(data, rows, model, name, n):
    features_, legal = design(data, rows, name, n)
    beta = np.array(model["beta"])
    z = features_ @ beta
    require(
        np.isfinite(z).all() and np.all(legal[:, 0]) and np.all(z[:, 0] == 0),
        "Illegal comparison",
    )
    return np.where(legal, z, -np.inf)


def task(trial):
    name, n, goal = trial
    data = _data
    start = monotonic()
    pred = np.full((len(data.ids), len(slots(name, n))), np.nan)
    records = {}
    for k, (a, b) in enumerate(zip(data.train, data.held, strict=True), 1):
        model = fit(data, a, name, n, goal)
        pred[b // 5] = predict(data, b, model, name, n)
        records[str(k)] = model
    width = BASE + len(records["1"]["beta"])
    require(not np.isnan(pred).any() and width <= 4096, "Unfilled decisions")
    key = f"{name}.{n}.{goal}"
    print(key, width, round(monotonic() - start, 2), flush=True)
    return key, dict(fits=records, count=width), pred


def trials():
    return [(name, n, goal) for name in KINDS for n in LIMITS for goal in OBJECTIVES]


def run(kit, base, out, workers):
    global _data
    start = monotonic()
    with Training(kit) as t:
        rows, stamp = twilight.read(t, base)
        d, truth = afterglow.read(t, base, base / "afterglow")
        _data = collect(t, base, d, rows)
    out.mkdir(exist_ok=False)
    models = {}
    predictions = {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for name, model, pred in pool.map(task, trials()):
            models[name] = model
            predictions[name] = pred
    path = out / "scores.npz"
    np.savez_compressed(path, **predictions)
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            objective=sha(pleiades.__file__),
            inputs=stamp,
            targets=truth,
            models=models,
            fitted=digest(models),
            scores=sha(path),
            seconds=monotonic() - start,
            workers=workers,
        ),
    )


def read(t, base):
    rows, stamp = twilight.read(t, base)
    _, truth = afterglow.read(t, base, base / "afterglow")
    root = base / "rayleigh"
    book = load(root / "manifest.json")
    file = root / "scores.npz"
    require(
        book["source"] == sha(__file__)
        and book["objective"] == sha(pleiades.__file__)
        and book["inputs"] == stamp
        and book["targets"] == truth
        and book["fitted"] == digest(book["models"])
        and book["scores"] == sha(file),
        "Changed selector",
    )
    with np.load(file, allow_pickle=False) as reader:
        scores = dict(reader)
    require(
        set(scores) == set(book["models"]) and len(scores) == len(trials()),
        "Missing predictions",
    )
    for name, n, goal in trials():
        key = f"{name}.{n}.{goal}"
        record = book["models"][key]
        require(
            scores[key].shape == (len(rows), len(slots(name, n)))
            and not np.isnan(scores[key]).any()
            and all(
                record["fits"][str(k)]["training"] == digest(a)
                for k, (a, _) in enumerate(t.folds, 1)
            ),
            "Different training rows",
        )
    return rows, scores, book["models"], digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
