"""Glint. Share a small physical score between whole-pose and atom tasks.

Each term has a shared value and an optional offset per ligand atom class.
The solved vector is collapsed to one coefficient per pair before inference.
No output from an in-sample atom fit becomes an input to a pose fit.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve
from research.tributary.kit import Training, load, sha, digest
from . import atomtargets, parhelion, polaris, sundial
from .samples import require

M = parhelion.WIDTH
K = parhelion.GROUPS
P = 23
ALL = P + (K + 1) * M


@dataclass
class Data:
    study: sundial.Study
    lanes: np.ndarray
    size: np.ndarray
    offset: np.ndarray
    buf: dict
    errors: np.ndarray
    table: np.ndarray


def prepare(t, base, joint, matching=False):
    s, g, nq, off, buf, key = parhelion.read(t, base)
    if matching:
        from . import ambit

        err, stamp = ambit.read(base / "ambit", s, off, key)
    else:
        err, stamp = atomtargets.read(base / "atomtargets", s, off, key)
    if joint:
        real = polaris.study(t, base, joint=True, features=False)[0]
        require(np.array_equal(real.grid, s.grid), "Changed shortlist")
        s = real
    path = base / "polaris/poses.npy"
    require(
        sha(path) == load(base / "polaris/manifest.json")["poses"],
        "Altered pose scores",
    )
    terms = np.load(path, allow_pickle=False, mmap_mode="r")
    return Data(s, g, nq, off, buf, err, terms), dict(atoms=key, supervision=stamp)


def features(table, ids, slots):
    """Per-source confidence and two fixed-coordinate energy totals."""
    raw = table[ids, :13]
    source = raw[np.where(slots < 9, 0, np.sum(slots < 9))]
    return np.column_stack(
        (
            slots == 0,
            slots == 9,
            slots >= 9,
            np.log1p(slots % 9),
            raw,
            raw[:, 8] - raw[:, 2],
            (raw - source)[:, [0, 2, 8]],
            table[ids, 13],
            table[ids, 39],
        )
    )


def block(d, h):
    slots = np.flatnonzero(d.lanes[h] >= 0)
    ids = d.lanes[h, slots]
    n = d.size[h]
    region = slice(d.offset[h], d.offset[h + 1])
    atom = d.buf["atom"][region].reshape(-1, n)
    env = d.buf["env"][region].reshape(-1, n, M)
    require(
        len(env) == len(ids)
        and np.array_equal(atom, np.broadcast_to(atom[0], atom.shape))
        and np.max(atom) < K,
        "Wrong identity",
    )
    return slots, ids, features(d.table, ids, slots), env, atom[0], region


def aggregate(x, env, classes):
    """The atom score acts linearly on each type-specific sum."""
    p, n, _ = env.shape
    tf = np.zeros((p, K, M), np.float32)
    for g in np.unique(classes):
        tf[:, g, :] = env[:, classes == g, :].sum(1)
    return np.column_stack(
        (x, tf.sum(1) / np.sqrt(n), tf.reshape(p, -1) / np.sqrt(n))
    ).astype("f")


def standard(target, weights, minimum=0.2):
    x = target - np.tensordot(weights, target, axes=(0, 0))
    return x / np.sqrt(
        np.maximum(minimum**2, np.tensordot(weights, x * x, axes=(0, 0)))
    )


def reduce_atoms(gram, rhs):
    """Accumulate normal equations in the shared-plus-typed basis."""
    g = np.zeros((ALL, ALL))
    b = np.zeros(ALL)
    shared = slice(P, P + M)
    for i in range(K):
        j = slice(P + M * (i + 1), P + M * (i + 2))
        for k in [j, shared]:
            g[k, j] += gram[i]
            g[k, shared] += gram[i]
            b[k] += rhs[i]
    return g, b


def equations(d, rows):
    s = d.study
    require(not s.held[rows].any(), "Included held atoms")
    weights = np.sqrt(s.weight[rows])
    weights /= weights.sum()
    atomgram = np.zeros((K, M, M))
    atomrhs = np.zeros((K, M))
    posegram = np.zeros((ALL, ALL))
    poserhs = np.zeros(ALL)
    for start in range(0, len(rows), 256):
        site, kind, y, mass, poses, labels = [], [], [], [], [], []
        for h, q in zip(
            rows[start : start + 256], weights[start : start + 256], strict=True
        ):
            slots, ids, u, x, c, region = block(d, h)
            dist = d.errors[region].reshape(len(slots), len(c))
            require(
                np.isfinite(dist).all()
                and np.isfinite(s.d[ids]).all()
                and np.all(s.y[ids] >= 0),
                "Held outcomes in local fit",
            )
            # Both lists get equal mass when both are full. A high rank in
            # either remains informative even when many proposals are missing.
            v = 1.0 / np.sqrt(1.0 + slots % 9)
            v = v / v.sum()
            quality = 0.6 * s.y[ids] + 0.4 * np.exp(-0.5 * (s.d[ids] / 1.45) ** 2)
            target = standard(quality, v)
            strength = np.exp(min(0.0, 0.8 * (2.8 - s.d[ids].min())))
            scale = np.sqrt(v * (q * strength)).astype("f")
            design = aggregate(u, x, c)
            poses.append((design - v.astype("f") @ design) * scale[:, None])
            labels.append(target * scale)
            # Atom tasks can use an otherwise bad list with a correct fragment.
            local = np.exp(-0.5 * (dist / 1.5) ** 2)
            certainty = np.exp(np.minimum(0.0, 0.9 * (2.5 - dist.min(0))))
            atomweights = np.sqrt(q * v[:, None] * certainty[None, :] / len(c))
            deviations = x - np.einsum("i,ijk->jk", v.astype("f"), x)
            site.append(deviations.reshape(-1, M))
            y.append(standard(local, v).ravel())
            mass.append(atomweights.ravel())
            kind.append(np.tile(c, len(ids)))
        a = np.concatenate(site)
        b = np.concatenate(y).astype("f")
        q = np.concatenate(mass).astype("f")
        groups = np.concatenate(kind)
        a *= q[:, None]
        b *= q
        for k in np.unique(groups):
            ix = groups == k
            m = a[ix]
            atomgram[k] += (m.T @ m).astype(float)
            atomrhs[k] += (m.T @ b[ix]).astype(float)
        x = np.concatenate(poses)
        posegram += (x.T @ x).astype(float)
        poserhs += (x.T @ np.concatenate(labels).astype("f")).astype(float)
    return (posegram, poserhs), reduce_atoms(atomgram, atomrhs)


def collapse(v):
    global_pose = v[:P]
    local = v[P:].reshape(-1, M)
    if len(local) == 0:
        return global_pose, np.zeros((1, M))
    return global_pose, local[:1] + local[1:] if len(local) > 1 else local


def specs():
    yield "prior", P, True, 0.0, 0.03
    for name, n in (("shared", P + M), ("typed", ALL)):
        yield name + ".atom", n, False, 1.0, 0.10
        for lam in (0.0, 0.35, 1.0, 3.0):
            for reg in (0.035, 0.20):
                yield f"{name}.{lam:g}.{reg:g}", n, True, lam, reg


def fit(eq, n, whole, atom, reg):
    (p, a), (g, b) = eq
    keep = slice(0 if whole else P, n)
    gram = atom * g[keep, keep]
    rhs = atom * b[keep]
    if whole:
        gram += p[keep, keep]
        rhs += a[keep]
    rates = reg * np.maximum(0.01, gram.diagonal())
    if whole:
        rates[:P] *= 0.25
        rates[:4] *= 0.2
    if n == ALL:
        rates[-K * M :] *= 3.0
    w = np.zeros(n)
    w[keep] = solve(gram + np.diag(rates), rhs, assume_a="pos")
    require(np.isfinite(w).all(), "Nonfinite local potential")
    return collapse(w)


def signed(x):
    return np.logaddexp(0, x) - np.log(2.0)


def predict(d, rows, fits):
    # One vectorized evaluation per case. These records never access labels.
    n = len(rows)
    names = list(fits)
    main = np.column_stack([fits[k][0] for k in names])
    local = np.stack([np.broadcast_to(fits[k][1], (K, M)) for k in names], axis=2)
    choices = {k: np.full((n, 18), -np.inf) for k in names}
    for k in ("shared.atom", "typed.atom"):
        for mode in ("weak", "strong"):
            choices[k + "." + mode] = np.full((n, 18), -np.inf)
    for i, h in enumerate(rows):
        slots, _, u, x, c, _ = block(d, h)
        total = u @ main
        scores = np.einsum("pnd,ndk->pnk", x, local[c], optimize=False)
        complete = total + scores.sum(1) / np.sqrt(len(c))
        for j, k in enumerate(names):
            choices[k][i, slots] = complete[:, j]
            if k.endswith(".atom"):
                h1 = scores[:, :, j]
                z = 2.0 * (h1 - h1.mean(0))
                choices[k + ".weak"][i, slots] = -signed(-z).sum(1) / np.sqrt(len(c))
                choices[k + ".strong"][i, slots] = signed(z).sum(1) / np.sqrt(len(c))
    return choices


def split(k):
    d = _data
    t0 = monotonic()
    train, check = d.study.split(k)
    eq = equations(d, train)
    print(k, "equations", round(monotonic() - t0, 2), flush=True)
    fits = {
        label: fit(eq, n, whole, atom, reg) for label, n, whole, atom, reg in specs()
    }
    pred = predict(d, check, fits)
    print(k, "done", round(monotonic() - t0, 2), flush=True)
    return (
        k,
        d.study.case[check],
        {name: [v.tolist(), w.tolist()] for name, (v, w) in fits.items()},
        pred,
    )


def run(kit, base, cache, out, joint=False, workers=1, matching=False):
    global _data
    with Training(kit) as t:
        require(cache.resolve() == (base / "polaris").resolve(), "Wrong source")
        d, source = prepare(t, base, joint, matching)
        _data = d
        s = d.study
        results = {}
        records = {}
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
            for k, ids, fits, pred in pool.map(split, range(1, 6)):
                for name, v in pred.items():
                    if name not in results:
                        results[name] = np.full((len(t.ids), 18), np.nan)
                    results[name][ids] = v
                for name, item in fits.items():
                    records.setdefault(name, {})[str(k)] = item
        models = {}
        choices = {}
        orig = s.choice[s.check]
        ix = np.arange(len(t.ids))
        sizes = {
            name: (n - P) + (P if whole else 0) for name, n, whole, _, _ in specs()
        }
        for name, z in results.items():
            require(np.isfinite(z[:, 0]).all() and not np.isnan(z).any(), "Missing fit")
            j = z.argmax(1)
            base_name = name.removesuffix(".strong").removesuffix(".weak")
            count = 915 + 679 + sizes[base_name]
            picks = parhelion.SLOTS[j]
            models[name] = dict(
                count=count,
                labels=source,
                folds=records[base_name],
                training=digest(records[base_name]),
            )
            choices[name] = picks
            if ".atom" in name:
                continue
            for limit in (0.50, 1.25):
                tag = f"{name}.hold{limit:g}"
                switch = z[ix, j] > z[ix, orig] + limit
                choices[tag] = np.where(switch, picks, orig)
                models[tag] = dict(count=count + 84, model=name, threshold=limit)
        sundial.save(out, s, __file__, models, choices)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for f in ("kit", "base", "cache", "out"):
        p.add_argument(f, type=Path)
    p.add_argument("--joint", action="store_true")
    p.add_argument("--matching", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
