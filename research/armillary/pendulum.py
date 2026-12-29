"""Pendulum. Estimate gradients from controlled perturbations and real samples.

All motion labels come from the training side of an exclusion. Neither the
Truss choice nor a fitted score is available to this program as an input to
the examples. The training archives carry the six unfitted searches.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.tributary import chemistry, eddy
from docking.rapids import sluice
from research.tributary import eddy as fit
from research.tributary.kit import Training, digest, load, write, sha
from research.tributary.sample import packet
from . import capsule, epicycle, equinox, libration, orrery, quadrant
from .samples import require


RIDGE = 0.05
SETS = ("measured", "search", "both")


def jitter(target, hinges, seed):
    """Displace in a whitened space of translation, rotation and torsion."""
    rng = np.random.default_rng(seed)
    j, chol, _ = libration.tangent(target, hinges)
    yield target
    for scale in (0.40, 0.9, 1.55):
        for _ in range(2):
            z = np.linalg.solve(chol.T, rng.normal(size=len(chol)))
            z *= scale / max(0.01, np.linalg.norm(j @ z) / np.sqrt(len(target)))
            dq = sluice.cap(j, z, radius=4.0, turn=0.9)
            for sign in [-1, 1]:
                yield eddy.move(target, hinges, sign * dq)


def take(counts, distance):
    """At most two examples from each unfitted search within 3.5 Angstrom."""
    require(
        len(counts) == 6
        and min(counts) > 0
        and sum(counts) == len(distance)
        and np.isfinite(distance).all(),
        "Bad search distances",
    )
    j = 0
    for n in counts:
        hits = np.flatnonzero(distance[j : j + n] < 3.5)
        if len(hits):
            yield j + hits[0]
            if len(hits) > 1:
                # Vary phasing across the list. The first nearby item and
                # the closest other candidate may have different strains.
                yield j + hits[1:][np.argmin(distance[j + hits[1:]])]
        j += n


def examples(t, base, rows, labels, maps, i):
    key = t.ids[i]
    inputs = t.inputs(key)
    system = chemistry.prepare(*inputs)
    raw = capsule.get(base / "orrery", rows[i])
    r = capsule.get(base / "quadrant", labels[i])["d"]
    matches = capsule.get(base / "epicycle", maps[i])
    a, xyz = t.targets.map_coordinates(inputs[1], t.data.read(key, "truth.sdf"))
    target = np.array(xyz)
    require(
        a == t.targets.molecule(inputs[1])[1]
        and len(target) == len(system.ligand)
        and np.array_equal(system.symmetry, raw["symmetry"]),
        "Bad molecular correspondence",
    )
    potential = libration.Potential(system)
    first = []
    for x in jitter(target, system.hinges, i + 5262):
        first.append(potential.example(x, target))
    second = []
    skipped = 0
    guard = sluice.Clearance(system)
    for j in take(raw["counts"], r):
        x = raw["xyz"][j]
        match = epicycle.closest(x, matches["positions"], matches["order"], r[j])
        corrected = guard.retract(x, 0.80)
        reach = np.sqrt(np.mean(np.sum((corrected - match) ** 2, axis=1)))
        if reach > 3.5:
            skipped += 1
            continue
        g, b = potential.example(corrected, match)
        reliability = np.exp(-0.25 * (reach / 1.6) ** 2)
        second.append((g * reliability, b * reliability))
    return first, second, skipped


def init(kit):
    global _kit
    _kit = packet(kit)


def batch(job):
    mask, ids = job
    base, rows, labels, maps, weights = _context
    x = [[], []]
    z = [[], []]
    counts = np.zeros(3, int)
    for i in ids:
        measured, search, skipped = examples(_kit, base, rows, labels, maps, i)
        counts += (len(measured), len(search), skipped)
        for j, block in enumerate((measured, search)):
            if not block:
                continue
            # One weight per complex in each stream, including molecules
            # with many rotatable bonds and many nearby samples.
            w = np.sqrt(np.sqrt(weights[i]) / (len(block) * len(block[0][1])))
            for features, rhs in block:
                x[j].append(features.astype("f") * np.float32(w))
                z[j].append(rhs.astype("f") * np.float32(w))
    result = []
    for xx, zz in zip(x, z, strict=True):
        if xx:
            a = np.concatenate(xx)
            b = np.concatenate(zz)
            result.append((a.T @ a, a.T @ b, len(b)))
        else:
            result.append(None)
    return mask, len(ids), counts, result


def source(t, base):
    control = load(base / "ephemeris/control.json")
    rows, proof = orrery.checked(t, base / "orrery", control)
    labels, key = quadrant.checked(base / "quadrant", base / "orrery")
    maps, map_proof = epicycle.read(t, base)
    stamp = dict(
        data=t.provenance(),
        mapping=map_proof,
        raw=proof,
        labels=key,
        code=sha(__file__),
        solver=sha(fit.__file__),
        energy=libration.source(),
        ridge=RIDGE,
    )
    return rows, labels, maps, stamp


def solve(eq):
    models = {}
    for name in SETS:
        if name == "both":
            g, b, n = (u + v for u, v in zip(eq["measured"], eq["search"], strict=True))
        else:
            g, b, n = eq[name]
        for style, cols in libration.SETS.items():
            beta = fit.fit((g[np.ix_(cols, cols)], b[cols], n), RIDGE)
            require(
                len(beta) == len(cols) and np.isfinite(beta).all(),
                "Invalid derivative fit",
            )
            models[name + "." + style] = beta.tolist()
    return models


def run(kit, base, out, workers):
    global _context
    start = monotonic()
    with Training(kit) as t:
        rows, labels, maps, stamp = source(t, base)
        weights = np.array([t.data.rows[key]["weight"] for key in t.ids])
        _context = base, rows, labels, maps, weights
        memberships = equinox.memberships(t)
        jobs = [
            (mask, ids[i : i + 96])
            for mask, ids in memberships.items()
            for i in range(0, len(ids), 96)
        ]
        eq = {p: {} for p in equinox.KEYS}
        total = np.zeros(3, int)
        n = 0
        with ProcessPoolExecutor(
            workers,
            initializer=init,
            initargs=(kit,),
            mp_context=mp.get_context("fork"),
        ) as pool:
            for mask, m, h, blocks in pool.map(batch, jobs):
                pairs = [(k,) for k in mask] + list(combinations(mask, 2))
                for name, stats in zip(SETS[:2], blocks, strict=True):
                    if stats is not None:
                        gram, rhs, count = stats
                        equinox.add(
                            eq,
                            pairs,
                            name,
                            (gram.astype(float), rhs.astype(float), count),
                        )
                n += m
                total += h
                print("Cases", n, *total, round(monotonic() - start, 2), flush=True)
        require(
            n == sum(map(len, memberships.values())) and total[0] == 13 * n,
            "Missing examples",
        )
        models = {}
        for pair in equinox.KEYS:
            train, check = equinox.split(t, pair)
            models[equinox.key(pair)] = dict(
                train=digest(train), check=digest(check), weights=solve(eq[pair])
            )
            print("Model", pair, round(monotonic() - start, 2), flush=True)
        write(
            out,
            dict(
                source=stamp,
                cases=n,
                counts=total.tolist(),
                models=models,
                sealed=digest(models),
            ),
        )


def read(t, base, file):
    _, _, _, stamp = source(t, base)
    book = load(file)
    data = book["models"]
    require(
        book["source"] == stamp
        and len(data) == len(equinox.KEYS)
        and digest(data) == book["sealed"],
        "Invalid motion model",
    )
    models = {}
    sizes = {s + "." + k: len(g) for s in SETS for k, g in libration.SETS.items()}
    for pair in equinox.KEYS:
        r = data[equinox.key(pair)]
        train, check = equinox.split(t, pair)
        require(
            r["train"] == digest(train)
            and r["check"] == digest(check)
            and set(r["weights"]) == set(sizes),
            "Wrong motion exclusions",
        )
        models[pair] = {}
        for name, beta in r["weights"].items():
            v = np.zeros(libration.WIDTH)
            columns = libration.SETS[name.split(".")[1]]
            require(
                len(beta) == len(columns) and np.isfinite(beta).all(),
                "Changed coefficients",
            )
            v[columns] = beta
            models[pair][name] = v
    return models, sizes, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
