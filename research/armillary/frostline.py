"""Frostline. Local packing and unexpected protein displacement.

All receptor-side inference sees only the protein records present in the PDB.
Additional values for the negative control are permuted within atom class.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree

from docking.tributary import chemistry
from research.tributary.kit import Training, sha, digest, write, load
from research.tributary.sample import packet
from . import _frostline, capsule, sundog
from .samples import require

WIDTH = _frostline.width
SHELLS = np.array([4.5, 6.3, 9.0])
SCALE = np.array([1.0, 3.0, 8.0])
LOCAL = 25
METRICS = ("observed", "permuted")


def columns():
    return {
        "packing": np.arange(32),
        "normalized": np.arange(32, 48),
        "within": np.arange(48, 64),
        "residual": np.arange(64, WIDTH),
        "joint": np.arange(WIDTH),
    }


def parse(pdb, rec):
    """Use standard protein atom records only. Mask ambiguous coordinate keys."""
    lookup = {}
    for line in pdb.splitlines():
        if line.startswith(b"ENDMDL"):
            break
        if (
            not line.startswith(b"ATOM  ")
            or len(line) < 66
            or line[16:17] not in (b" ", b"A", b"1")
        ):
            continue
        try:
            p = tuple(float(line[j : j + 8]) for j in (30, 38, 46))
            value = float(line[60:66])
        except ValueError:
            continue
        lookup[p] = (
            value if p not in lookup and np.isfinite(value) and value > 0 else np.nan
        )
    return np.array(
        [lookup.get(tuple(r[:3]), np.nan) if r[7] == 0 else np.nan for r in rec]
    )


def structure(rec):
    atoms = np.flatnonzero(rec[:, 7] == 0)
    parts = rec[atoms]
    res = parts[:, 6].astype(int)
    shape = (len(rec), 3)
    density = np.zeros(shape)
    if not len(atoms):
        return density, np.zeros(0, int), np.zeros(0, int), np.empty(0)
    pairs = cKDTree(parts[:, :3]).query_pairs(SHELLS[-1], output_type="ndarray")
    a, b = atoms[pairs[res[pairs[:, 0]] != res[pairs[:, 1]]].T]
    i, j = np.r_[a, b], np.r_[b, a]
    d2 = np.sum((rec[i, :3] - rec[j, :3]) ** 2, axis=1)
    for col, r in enumerate(SHELLS):
        w = np.maximum(0.0, 1.0 - d2 / (r * r)) ** 2
        density[:, col] = np.bincount(i, w, minlength=len(rec))
    return density, i, j, np.exp(-d2 / 32.0)


def design(rec, density):
    kind = rec[:, 3].astype(int)
    x = np.column_stack(
        [
            np.ones(len(kind)),
            np.eye(17)[kind],
            rec[:, 5],
            density / SCALE,
            np.log1p(density),
        ]
    )
    require(x.shape == (len(rec), LOCAL) and np.isfinite(x).all(), "Incomplete packing")
    return x


def ridge(x, y, residue):
    """Exact leave-one-residue-out residuals from a single hat matrix.

    The returned coefficients are for the full per-receptor regression. Use
    its common density slope to compute the change due to extra neighbors.
    """
    g = x.T @ x
    g.flat[:: 1 + len(g)] += max(0.1, len(x) * 0.002)
    influence = np.linalg.solve(g, x.T)
    beta = influence @ y
    residual = y - x @ beta
    order = np.argsort(residue, kind="stable")
    for ids in np.split(order, np.flatnonzero(np.diff(residue[order])) + 1):
        if not len(ids):
            continue
        residual[ids] = np.linalg.solve(
            np.eye(len(ids)) - x[ids] @ influence[:, ids], residual[ids]
        )
    return beta, residual


def prepare(rec, b, context, shuffle=False):
    density, i, j, w = context
    require(
        b.shape == (len(rec),) and density.shape == (len(rec), 3),
        "Bad displacement table",
    )
    fields = np.zeros((len(rec), 8))
    fields[:, :3] = density
    valid = np.isfinite(b) & (b > 0) & (rec[:, 7] == 0)
    take = np.flatnonzero(valid)
    null = (fields, np.zeros(6))
    if len(take) < 30 or np.ptp(b[take]) < 1.0e-4 or len(np.unique(rec[take, 6])) < 4:
        return null
    raw = np.log(b[take])
    med = np.median(raw)
    dispersion = max(1.4826 * np.median(np.abs(raw - med)), 0.05)
    z = np.zeros(len(rec))
    z[take] = np.clip((raw - med) / dispersion, -3, 3)
    if shuffle:
        # No labels and no inter-protein swaps. Hold the atom class fixed.
        rng = np.random.default_rng(20371)
        groups = rec[take, 3] + 17 * rec[take, 5]
        for k in np.unique(groups):
            ids = take[groups == k]
            z[ids] = rng.permutation(z[ids])
    res = rec[:, 6].astype(int)
    n = np.bincount(res[take])
    subtotal = np.bincount(res[take], z[take])
    v = res[take]
    same = (z[take] * n[v] - subtotal[v]) / np.maximum(n[v] - 1, 1)
    w = w * valid[j]
    denominator = np.bincount(i, w, minlength=len(rec))
    total = np.bincount(i, w * z[j], minlength=len(rec))
    outside = np.where(
        denominator > 0.01, z - total / np.maximum(0.01, denominator), 0.0
    )
    x = design(rec, density)
    beta, residual = ridge(x[take], z[take], v)
    fields[take, 3] = 1.0
    fields[take, 4:] = np.column_stack(
        [z[take], same, outside[take], np.clip(residual, -4, 4)]
    )
    return fields, np.r_[beta[-6:-3] / SCALE, beta[-3:]]


def measure(system, xyz, features):
    v = _frostline.measure(system.protein, system.ligand, xyz, *features)
    require(
        v.shape == (len(xyz), WIDTH) and np.isfinite(v).all(),
        "Invalid receptor observations",
    )
    return v


def init(kit):
    global _t
    _t = packet(kit)


def task(i):
    start = monotonic()
    base, rows, study, out, frozen = _job
    r = capsule.get(base / "azimuth", rows[i])
    inputs = _t.inputs(_t.ids[i])
    system = chemistry.prepare(*inputs)
    rec = system.protein
    b = parse(inputs[0], rec)
    context = structure(rec)
    slots = study.grid[study.case == i, :9]
    ids = slots[slots >= 0]
    hit = r["origin"] == 0
    require(
        np.array_equal(study.raw[ids], r["raw"][hit])
        and np.array_equal(
            r["fold"][hit],
            np.broadcast_to(study.fold[study.case == i, None], slots.shape)[slots >= 0],
        ),
        "Unmatched pose",
    )
    for j, mode in enumerate(METRICS):
        feature = prepare(rec, b, context, shuffle=(mode == "permuted"))
        out[j, ids] = measure(system, r["xyz"][hit], feature)
        if j == 0:
            status = int(feature[0][:, 3].sum())
            record = capsule.put(
                frozen, i, fields=feature[0], beta=feature[1], receptor=rec
            )
    return dict(
        **record,
        protein=int((rec[:, 7] == 0).sum()),
        usable=status,
        inputs=len(ids),
        seconds=monotonic() - start,
    )


def source(proof):
    return dict(
        table=proof,
        code=sha(__file__),
        kernel=sha(Path(__file__).with_suffix(".cpp")),
        atoms=sha(chemistry.__file__),
    )


def run(kit, base, folder, workers):
    global _job
    start = monotonic()
    with Training(kit) as t:
        study, rows, proof = sundog.stamp(t, base)
    folder.mkdir(exist_ok=False)
    p = folder / "contact.npy"
    values = np.lib.format.open_memmap(
        p, mode="w+", shape=(len(METRICS), len(study.x), WIDTH), dtype="f"
    )
    values[:] = 0.0
    _job = base, rows, study, values, folder
    records = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, record in enumerate(pool.map(task, range(len(rows)), chunksize=3), 1):
            records.append(record)
            if i == 1 or i % 500 == 0 or i == len(rows):
                print(
                    i,
                    sum(r["usable"] > 0 for r in records),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    values.flush()
    require(np.isfinite(values).all(), "Bad sensor")
    write(
        folder / "manifest.json",
        dict(
            source=source(proof),
            records=records,
            sealed=digest(records),
            file=sha(p),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    s, ring, proof = sundog.read(t, base)
    folder = base / "frostline"
    stamp = load(folder / "manifest.json")
    control = load(base / "sundog/manifest.json")["source"]
    require(
        stamp["source"] == source(control)
        and stamp["sealed"] == digest(stamp["records"])
        and stamp["file"] == sha(folder / "contact.npy"),
        "Unexpected thermal data",
    )
    values = np.load(folder / "contact.npy", mmap_mode="r", allow_pickle=False)
    require(
        values.shape == (len(METRICS), len(s.x), WIDTH)
        and np.isfinite(values).all()
        and np.array_equal(values[0, :, :32], values[1, :, :32]),
        "Shuffled packing changed",
    )
    return s, ring, values, dict(planes=proof, sensors=digest(stamp))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
