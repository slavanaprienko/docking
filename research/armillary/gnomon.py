"""Gnomon. How stable is the proposed chemical orientation?

Predict a local displacement for each alternative without reference to its
accuracy. Resolve the contact energy, gradient and response in the physical
coordinates of the ligand. Use only an allowed, doubly excluded potential
on every example that will train an orientation selector.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import solve_triangular

from docking.rapids import sluice
from docking.tributary import chemistry, eddy
from research.tributary.kit import Training, sha, digest, load, write
from research.tributary.sample import packet
from . import capsule, equinox, libration, pendulum, roseglass, sundog
from .samples import require

MODEL = "both.oriented"
SECTIONS = (
    "total",
    "mean",
    "common",
    "complement",
    "hetero",
    "apolar",
    "other",
    "metal",
    "specific",
    "radial",
    "angular",
    "inner",
    "middle",
    "outer",
)
DISTANCES = ("rms", "mean", "largest", "tail", "apolar", "polar", "rings", "terminals")
STRESS = (
    "raw",
    "projected",
    "strained",
    "translation",
    "rotation",
    "torsion",
    "work",
    "predictable",
)
BASIN = (
    "free.gain",
    "corrected.gain",
    "linear.gain",
    "retreat",
    "free.step",
    "loss.clipped",
    "ratio",
    "min.gap",
    "translation.cost",
    "translation.asymmetry",
    "translation.climb",
    "translation.worst",
    "rotation.cost",
    "rotation.asymmetry",
    "rotation.climb",
    "rotation.worst",
)
COLUMNS = [
    *("score." + k for k in SECTIONS),
    *("stress." + k for k in STRESS),
    *(k + "." + s for k in ("gradient", "motion", "residual") for s in DISTANCES),
    *("basin." + k for k in BASIN),
]
WIDTH = len(COLUMNS)


def indices():
    a = len(SECTIONS)
    b = WIDTH - len(BASIN)
    return dict(
        energy=np.arange(a),
        mobility=np.arange(a, b),
        basin=np.arange(b, WIDTH),
        response=np.arange(WIDTH),
    )


def channels(v, n):
    require(v.shape == (libration.WIDTH,) and n > 0, "Wrong score terms")
    block = v.reshape(-1, 12)
    raw = block.sum(0)
    total = v.sum()
    return [
        total,
        total / n,
        *block[:6].sum(1),
        block[6:].sum(),
        raw[:8].sum(),
        raw[8:].sum(),
        raw[:3].sum(),
        raw[3:6].sum(),
        raw[6:8].sum(),
    ]


def masks(system):
    atoms = list(system.mol.GetAtoms())
    polar = np.array([a.GetAtomicNum() in {7, 8, 16} for a in atoms])
    return (
        ~polar,
        polar,
        np.array([a.IsInRing() for a in atoms]),
        np.array([len(v) == 1 for v in system.edges]),
    )


def summarize(v, groups):
    d = np.linalg.norm(v.reshape(-1, 3), axis=1)
    tail = np.sort(d)[-max(1, len(d) // 5) :]
    return [
        np.sqrt(np.mean(d * d)),
        d.mean(),
        d.max(),
        tail.mean(),
        *(d[mask].mean() if mask.any() else 0.0 for mask in groups),
    ]


def probes(x):
    """Six paired rigid displacements of similar heavy atom RMS length."""
    centered = x - x.mean(0)
    _, axes = np.linalg.eigh(centered.T @ centered)
    for axis in axes.T:
        for sign in (-1, 1):
            yield x + sign * 0.40 * axis
    for axis in axes.T:
        r = np.sqrt(np.mean(np.sum(np.cross(centered, axis) ** 2, axis=1)))
        theta = min(0.28, 0.4 / max(r, 1e-4))
        for sign in (-1, 1):
            yield centered @ eddy.rotation(sign * theta * axis) + x.mean(0)


def stability(v):
    left, right = v.reshape(3, 2).T
    return [v.mean(), abs(left - right).mean(), max(0.0, -v.min()), v.max()]


def measure(potential, x, beta, guard, groups):
    require(
        beta.shape == (libration.WIDTH,) and np.isfinite(beta).all(),
        "Wrong contact weights",
    )
    system = potential.system
    hinges = system.hinges
    j, chol, map_ = libration.tangent(x, hinges)
    phi, raw = potential.batch(x[None], True)
    score = phi[0] * beta
    force = raw[0] @ beta
    projection = map_ @ force
    free = solve_triangular(chol.T, projection, lower=False)
    delta = sluice.cap(j, free, radius=0.65, turn=0.32)
    motion = j @ delta
    strain = force - j @ free
    magnitude = force @ force
    available = projection @ projection
    stress = [
        magnitude,
        available,
        strain @ strain,
        *(np.linalg.norm(delta[r]) for r in (slice(3), slice(3, 6), slice(6, None))),
        motion @ force,
        available / max(magnitude, 1.0e-12),
    ]
    moved = eddy.move(x, hinges, delta)
    final = guard.retract(moved, 0.8)
    values = (
        potential.batch(np.stack((moved, final, *probes(x))), False)[0] @ beta
        - score.sum()
    )
    a, b = values[:2]
    gain = (final - x).ravel() @ force
    basin = [
        a,
        b,
        gain,
        np.linalg.norm(final - moved),
        np.linalg.norm(moved - x),
        a - b,
        b / max(0.1, abs(gain)),
        guard.gap(final),
        *stability(-values[2:8]),
        *stability(-values[8:]),
    ]
    vec = np.array(
        [
            *channels(score, len(x)),
            *stress,
            *(q for value in (force, motion, strain) for q in summarize(value, groups)),
            *basin,
        ]
    )
    require(vec.shape == (WIDTH,) and np.isfinite(vec).all(), "Incomplete response")
    return vec


def source(t, base):
    s, rows, stamp = sundog.stamp(t, base)
    weights, sizes, proof = pendulum.read(t, base, base / "pendulum.json")
    require(sizes[MODEL] == libration.WIDTH, "Missing contact coefficients")
    pair = roseglass.allocation(s)
    for a in equinox.KEYS:
        used, _ = equinox.split(t, a)
        test = {t.ids[i] for i, p in zip(s.case, pair, strict=True) if p == a}
        require(not set(used).intersection(test), "In-sample motion")
    info = dict(
        code=sha(__file__),
        energy=proof,
        measurements=stamp,
        model=MODEL,
        split=digest(pair),
        terms=COLUMNS,
    )
    return s, rows, {k: w[MODEL] for k, w in weights.items()}, pair, info


def init(kit):
    global _t
    _t = packet(kit)


def work(i):
    base, s, rows, models, pair, table = _bank
    record = capsule.get(base / "azimuth", rows[i])
    system = chemistry.prepare(*_t.inputs(_t.ids[i]))
    energy = libration.Potential(system)
    guard = sluice.Clearance(system)
    atom = masks(system)
    done = 0
    for j in np.flatnonzero(s.case == i):
        sel = np.flatnonzero((record["origin"] == 0) & (record["fold"] == s.fold[j]))
        ids = s.grid[j, :9]
        ids = ids[ids >= 0]
        require(np.array_equal(record["raw"][sel], s.raw[ids]), "Pose mapping changed")
        for u, v in zip(sel, ids, strict=True):
            table[v] = measure(energy, record["xyz"][u], models[pair[j]], guard, atom)
        done += len(sel)
    return done


def run(kit, base, out, workers):
    global _bank
    start = monotonic()
    with Training(kit) as t:
        s, rows, weights, pairs, info = source(t, base)
    out.mkdir(exist_ok=False)
    dest = out / "behavior.npy"
    table = np.lib.format.open_memmap(dest, "w+", dtype="f", shape=(len(s.y), WIDTH))
    table.fill(0)
    _bank = base, s, rows, weights, pairs, table
    count = 0
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, n in enumerate(pool.map(work, range(len(rows)), chunksize=5), 1):
            count += n
            if i in (1, len(rows)) or i % 500 == 0:
                print(i, count, round(monotonic() - start, 1), flush=True)
    table.flush()
    require(
        count == np.sum(s.grid[:, :9] >= 0) and np.isfinite(table).all(),
        "Missing responses",
    )
    write(
        out / "manifest.json",
        dict(
            source=info,
            file=sha(dest),
            cases=len(rows),
            poses=count,
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    s, _, _, _, stamp = source(t, base)
    folder = base / "gnomon"
    index = load(folder / "manifest.json")
    path = folder / "behavior.npy"
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        index["source"] == stamp
        and index["file"] == sha(path)
        and data.shape == (len(s.y), WIDTH)
        and np.isfinite(data).all()
        and len(t.ids) == index["cases"]
        and index["poses"] == np.sum(s.grid[:, :9] >= 0),
        "Unverified response measurements",
    )
    return s, data, digest(index)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
