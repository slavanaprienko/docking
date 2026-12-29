"""Fit compact first-stage energies on five folds and ten purged intersections.

For every case we accumulate only into training sets that actually contain
that case. Batches of the Reach control use the original accumulation order.
No use of the original selector, a historical full-data fit, or check results.
"""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.linalg import solve

from docking.keystone import truss
from research.keystone import truss as compact
from research.quartz import nested
from research.rapids import current, loom
from research.tributary.kit import Training, digest, sha, load, write
from research.tributary.training import target
from . import orrery, quadrant, capsule
from .samples import require

KEYS = tuple((i,) for i in range(1, 6)) + nested.PAIRS


def key(pair):
    return "+".join(str(k) for k in pair)


def split(t, pair):
    return t.folds[pair[0] - 1] if len(pair) == 1 else nested.split(t, pair)


def memberships(t):
    by_mask = defaultdict(list)
    ids = current.partition(t)
    for i, name in enumerate(t.ids):
        if ids[name]:
            by_mask[ids[name]].append(i)
    for pair in KEYS:
        direct, check = split(t, pair)
        expected = [
            t.ids[i]
            for mask, hits in by_mask.items()
            if set(pair) <= set(mask)
            for i in hits
        ]
        require(
            set(expected) == set(direct)
            and not (set(expected) & set(check))
            and len(expected) == len(direct),
            "Wrong fit membership",
        )
    return dict(sorted(by_mask.items()))


def setup(t, base):
    control = load(base / "ephemeris/control.json")
    motion = load(base / "ephemeris/motion.json")
    rows, m = orrery.checked(t, base / "orrery", control)
    truth, p = quadrant.checked(base / "quadrant", base / "orrery")
    require(
        motion["control"] == digest(control)
        and motion["data"] == t.provenance()
        and set(motion["inner"]) == {key(pair) for pair in nested.PAIRS},
        "Wrong force coefficients",
    )
    require(len(truth) == len(rows), "Missing labels")
    return (
        control,
        motion,
        rows,
        truth,
        dict(controls=digest(control), motion=digest(motion), inputs=m, geometry=p),
    )


def stats(examples):
    x, y, w, unit = zip(*examples, strict=True)
    scale = np.sqrt(np.concatenate(w)).astype(np.float32)[:, None]
    design = np.concatenate(x).astype(np.float32, copy=False) * scale
    out = np.concatenate(y).astype(np.float32, copy=False) * scale
    return (
        (design.T @ design).astype(np.float64),
        (design.T @ out).astype(np.float64),
        sum(unit),
    )


def fit_blocks(t, load_one):
    results = {pair: {} for pair in KEYS}
    for mask, ids in memberships(t).items():
        pairs = [(a,) for a in mask] + list(combinations(mask, 2))
        for a in range(0, len(ids), 128):
            batch = defaultdict(list)
            for index in ids[a : a + 128]:
                item = load_one(index)
                batch["reach"].append(next(item))
                for name, value in item:
                    batch[name].append(value)
                # Use smaller blocks for the full ensemble.
                if len(batch.get("six", ())) >= 32:
                    for name in ("six", "focus"):
                        add(results, pairs, name, stats(batch.pop(name)))
            for name, blocks in batch.items():
                if blocks:
                    add(results, pairs, name, stats(blocks))
        print("Fitted mask", mask, len(ids), flush=True)
    return results


def add(results, pairs, name, parts):
    g, b, u = parts
    require(
        np.isfinite(g).all() and np.isfinite(b).all() and u > 0, "Bad normal equations"
    )
    for pair in pairs:
        if name not in results[pair]:
            results[pair][name] = [np.zeros_like(g), np.zeros_like(b), 0.0]
        totals = results[pair][name]
        totals[0] += g
        totals[1] += b
        totals[2] += u


def observations(data, label, weight):
    counts = data["counts"]
    d = label["d"]
    x = compact.project(data["x"].T.copy())
    a, b = counts[:2]
    idx = slice(a, a + b)
    require(
        len(d) == len(x) == sum(counts)
        and len(label["y"]) == b
        and np.isfinite(d).all(),
        "Unmatched raw features",
    )
    row = loom.Alternative(x[idx], label["y"], weight, d[idx], None)
    yield current.preference(row, x[idx], d[idx])
    # Primary target, tolerance for near misses, and preference for the closest
    # alternatives. The first two columns remain the registered Truss controls.
    row = loom.Alternative(x, d, weight, d, None)
    soft = np.exp(-0.5 * (d / 1.55) ** 2)
    broad = 1.0 / (1 + (d / 2.3) ** 3)
    y = np.column_stack((target(d), soft, broad, np.minimum(d, 6.0) * (-1.0)))
    yield "six", current.preference(row, x, d, ys=y)
    # Native ranking within each search is label-independent. Take a common
    # number from the front of each list, keeping every search represented.
    tops = np.concatenate(
        [
            np.arange(min(32, n)) + s
            for n, s in zip(counts, np.r_[0, np.cumsum(counts[:-1])], strict=True)
        ]
    )
    competitors = loom.Alternative(x[tops], d[tops], weight, d[tops], None)
    yield "focus", current.preference(competitors, x[tops], d[tops], ys=y[tops])


def estimates(equations):
    for name, (g, b, unit) in equations.items():
        gram, rhs = g / unit, b / unit
        if name == "reach":
            yield "reach", compact.fit_score(gram, rhs[:, 1])
            continue
        scale = np.maximum(gram.diagonal(), 0.04)
        scale[[truss.COLUMNS.index(v) for v in truss.BURIED]] *= 0.5
        for penalty in (0.01, 0.045):
            w = solve(gram + penalty * np.diag(scale), rhs, assume_a="pos")
            for j, which in enumerate(("hit", "smooth", "broad", "capped")):
                yield f"{name}-{which}-{penalty}", w[:, j]


def fit(kit, base, out):
    start = monotonic()
    with Training(kit) as t:
        ctrl, motion, rows, labels, evidence = setup(t, base)

        def load_one(j):
            return observations(
                capsule.get(base / "orrery", rows[j]),
                capsule.get(base / "quadrant", labels[j]),
                t.data.rows[t.ids[j]]["weight"],
            )

        eq = fit_blocks(t, load_one)
        stored = {}
        errors = {}
        for pair in KEYS:
            train, check = split(t, pair)
            result = dict(estimates(eq[pair]))
            if len(pair) == 1:
                original = ctrl["parameters"][key(pair)]["score"]
                errors[key(pair)] = float(max(abs(result["reach"] - original)))
            stored[key(pair)] = dict(
                fit=digest(train),
                check=digest(check),
                n=len(train),
                weights={m: w.tolist() for m, w in result.items()},
            )
        print(
            "Max absolute differences",
            errors,
            "wall",
            round(monotonic() - start, 2),
            flush=True,
        )
        require(
            max(errors.values()) < 1.0e-5, "Unexpected difference in the control replay"
        )
        write(
            out,
            dict(
                source=sha(__file__),
                core=sha(compact.__file__),
                data=t.provenance(),
                error=errors,
                evidence=evidence,
                models=stored,
                checksum=digest(stored),
            ),
        )


def verified(t, base, file):
    control, motion, rows, labels, evidence = setup(t, base)
    book = load(file)
    require(
        book["source"] == sha(__file__)
        and book["core"] == sha(compact.__file__)
        and book["data"] == t.provenance()
        and book["evidence"] == evidence
        and book["checksum"] == digest(book["models"])
        and set(book["models"]) == {key(pair) for pair in KEYS},
        "Orphan fit",
    )
    registry = {}
    for pair in KEYS:
        train, check = split(t, pair)
        m = book["models"][key(pair)]
        require(
            (m["fit"], m["check"], m["n"])
            == (digest(train), digest(check), len(train)),
            "Wrong fitted cases",
        )
        weights = {k: np.asarray(v) for k, v in m["weights"].items()}
        if len(pair) == 1:
            prior = control["parameters"][key(pair)]
            require(
                np.max(abs(weights["reach"] - prior["score"])) < 1.0e-5,
                "Drift in the score reconstruction",
            )
            weights["reach"] = np.asarray(prior["score"])
            force = prior["force"]
        else:
            force = motion["inner"][key(pair)]
        require(
            all(len(v) == 609 and np.isfinite(v).all() for v in weights.values())
            and len(force) == 306
            and np.isfinite(force).all(),
            "Score or field changed",
        )
        registry[pair] = weights, np.asarray(force)
    return control, rows, labels, registry, digest(book)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("kit", "base", "out"):
        p.add_argument(n, type=Path)
    fit(**vars(p.parse_args()))
