"""Combine positions supported by complementary scores and subsets of searches."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import softmax
from docking.rapids import ford, sluice
from docking.tributary import chemistry
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet
from . import (
    bluehour,
    capsule,
    ephemeris,
    gemini,
    horologe,
    moonpool,
    moonrise,
    rayleigh,
    rhea,
)
from .samples import require

KEYS = ("balance", "agree.residual", "agree.planes")


def models(params, fit):
    d = {
        k: np.array(value)
        for k, value in params["small"].items()
        if k in ("planes", "residual")
    }
    return (
        (np.array(params["model"]["selector"]), d),
        np.array(fit["beta"]),
    )


def recipe():
    yield "", "o", "pool", "mean"
    for key in ("or", "oc", "orc"):
        yield "." + key, key, "pool", "mean"
        for method in ("separate", "omit", "combine"):
            if method == "omit" and len(key) == 2:
                continue
            for score in ("mean", "log"):
                yield f".{method}.{score}.{key}", key, method, score


def counts():
    return {
        "truss": 999,
        **{k + tag: v for k, v in moonrise.BUDGET.items() for tag, *_ in recipe()},
    }


def composition(key, method):
    if method == "pool":
        return ((key, 1.0),)
    removed = tuple(key[:i] + key[i + 1 :] for i in reversed(range(len(key))))
    if method == "combine":
        return ((key, 0.5), *((name, 0.5 / len(removed)) for name in removed))
    require(method in ("separate", "omit"), "Unknown composition")
    return tuple(
        (name, 1 / len(key)) for name in (key if method == "separate" else removed)
    )


def learned(xyz, x, index, pair, weights):
    """Evaluate the original density decision on two unequal length lists."""
    split, old, _ = index
    ids = rayleigh.indices(split, len(xyz) - split)
    table = np.zeros((1, 18, 358))
    table[0, ids] = x
    rel = np.zeros((1, 3, 18, 18), "f")
    rel[0][:, ids[:, None], ids] = pair
    legal = np.zeros((1, 18), bool)
    legal[0, ids] = True
    design, mask = rayleigh.features(table, legal, rel, "space", 9)
    score = design[0] @ weights
    _, _, pick, prob = bluehour.mixture(pair[0], int(old), score[mask[0]])
    return xyz, pick, prob


def decisions(system, data, heads, weights):
    x, xyz, idx, pair = (data[k] for k in ("x", "xyz", "index", "pair"))
    split = int(idx[0])
    chosen = []
    # Balance and its two compact companions share the same primary model.
    # The joint decision has a separate, exclusive budget.
    for part, old in zip(
        (slice(None, split), slice(split, None)), idx[1:], strict=True
    ):
        z = x[part] - x[part][:1]
        prior, compact = heads
        baseline = z[:5, :330] @ prior
        j = horologe.decide(baseline, int(old), 1.25)
        p = softmax(baseline)
        pts = xyz[part][: len(p)]
        alternatives = {"balance": (pts, j, p)}
        for name, beta in compact.items():
            second = z[:5] @ beta
            challenger = horologe.decide(second, int(old), 0.5)
            pick = j if challenger == j else int(old)
            alternatives["agree." + name] = (pts, pick, (p + softmax(second)) / 2)
        chosen.append(alternatives)
    result = {"joint": learned(xyz, x, idx, pair, weights)}
    for key in KEYS:
        pts, ix, p = zip(*[a[key] for a in chosen], strict=True)
        all_ = np.concatenate(pts)
        d2 = ford.pair_distances(all_, system.symmetry)
        _, j, _, mass = gemini.combine(d2, ix, p)
        result[key.split(".")[-1]] = all_, j, mass
    return result


def merge(d2, probabilities, weights):
    """Arithmetic support and a background-smoothed geometric mean across subsets."""
    w = np.asarray(weights, float)
    require(
        np.isfinite(w).all()
        and len(w) == len(probabilities)
        and min(w) > 0
        and abs(w.sum() - 1) < 1e-9
        and all(
            p.ndim == 1
            and np.isfinite(p).all()
            and min(p) >= 0
            and abs(p.sum() - 1) < 1e-9
            for p in probabilities
        ),
        "Invalid subset support",
    )
    offsets = np.cumsum([0] + list(map(len, probabilities)))
    require(
        d2.shape == (offsets[-1], offsets[-1])
        and np.isfinite(d2).all()
        and d2.min() >= 0,
        "Mismatched orientation distances",
    )
    kernel = np.exp(-0.5 * d2 / 1.4**2)
    support = np.column_stack(
        [
            kernel[:, offsets[i] : offsets[i + 1]] @ p
            for i, p in enumerate(probabilities)
        ]
    )
    mass = np.concatenate([a * p for a, p in zip(w, probabilities, strict=True)])
    linear = int((support @ w).argmax())
    robust = int((np.log(0.05 + 0.95 * support) @ w).argmax())
    return (linear, robust), mass


def predictions(s, guard, data, shared, models):
    yield "truss", data["truss"]
    pool = {}
    for key in moonpool.groups(shared):
        record = {
            k[len(key) + 1 :]: v for k, v in data.items() if k.startswith(key + "_")
        }
        pool[key] = decisions(s, record, *models)
    for head in moonrise.BUDGET:
        cache = {}
        for suffix, raw, method, score in recipe():
            key = moonpool.unique(raw, shared)
            blend = composition(key, method)
            if blend not in cache:
                if method == "pool":
                    xyz, j, p = pool[key][head]
                    picks = (j, j)
                else:
                    points, _, probs = zip(
                        *(pool[name][head] for name, _ in blend), strict=True
                    )
                    xyz = np.concatenate(points)
                    picks, p = merge(
                        ford.pair_distances(xyz, s.symmetry),
                        probs,
                        [w for _, w in blend],
                    )
                points = {
                    k: rhea.movement(s, guard, xyz, k, p) for k in dict.fromkeys(picks)
                }
                cache[blend] = [points[k] for k in picks]
            yield head + suffix, cache[blend][int(score == "log")]


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, ctrl, params, rows, fits, expected, registry = _ctx
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    r = rows[i]
    k = str(r["fold"])
    data = capsule.get(base / "moonpool", r)
    choice = models(params[k], fits[k])
    answers = dict(predictions(s, sluice.Clearance(s), data, r["shared"], choice))
    xyz = np.stack(list(answers.values()))
    require(
        list(answers) == list(registry)
        and np.isfinite(xyz).all()
        and ephemeris.fingerprint(s.mol, xyz[0]) == ctrl["expected"][i],
        f"Missing decision {i}",
    )
    for name, ref in expected[i].items():
        require(
            ephemeris.fingerprint(s.mol, answers[name]) == ref,
            f"Different independent control {i} {name}",
        )
    return dict(
        **capsule.put(out, i, xyz=xyz),
        fold=int(k),
        positions=len(answers),
        seconds=monotonic() - start,
    )


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        args, stamp = moonpool.read(t, base)
        n = len(t.ids)
    registry = counts()
    require(len(registry) == 73 and max(registry.values()) <= 4096, "Unexpected budget")
    _ctx = base, out, *args, registry
    out.mkdir(exist_ok=False)
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for j, r in enumerate(pool.map(one, range(n), chunksize=2), 1):
            rows.append(r)
            if j in (1, 10, n) or j % 200 == 0:
                print(j, n, len(registry), round(monotonic() - start, 2), flush=True)
    write(
        out / "manifest.json",
        dict(
            training=args[0]["data"],
            control=digest(args[0]),
            orientations=stamp,
            source=sha(__file__),
            models=registry,
            names=list(registry),
            baseline="truss",
            rows=rows,
            frozen=digest(rows),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
