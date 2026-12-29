"""Archive unregularized motion statistics from the five-fold training handoff.

Verify the five excluded fits before storing the full training normal equations.
No decision, calibrated parameter, or fitting model from the latter is supplied
to a development fold. The full equations are for refitting after qualification.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from research.tributary.kit import Training, digest, sha, write, load
from . import equinox, pendulum, libration
from .samples import require


def batches(t):
    groups = equinox.memberships(t)
    accounted = [i for ids in groups.values() for i in ids]
    require(len(set(accounted)) == len(accounted), "Duplicate training row")
    remainder = sorted(set(range(len(t.ids))) - set(accounted))
    if remainder:
        groups[()] = remainder
    jobs = [
        (mask, ids[i : i + 96])
        for mask, ids in groups.items()
        for i in range(0, len(ids), 96)
    ]
    require(
        sorted(i for _, batch in jobs for i in batch) == list(range(len(t.ids))),
        "Missing training observations",
    )
    return jobs


def run(kit, base, out, workers):
    start = monotonic()
    with Training(kit) as t:
        rows, labels, maps, stamp = pendulum.source(t, base)
        weights = np.array([t.data.rows[key]["weight"] for key in t.ids])
        pendulum._context = base, rows, labels, maps, weights
        jobs = batches(t)
        models, _, origin = pendulum.read(t, base, base / "pendulum.json")
        size = len(t.ids)
        proof = dict(
            training=t.provenance(),
            inputs=stamp,
            source=sha(__file__),
            reference=origin,
        )
    eq = {(k,): {} for k in range(6)}
    out.mkdir(exist_ok=False)
    n = 0
    counts = np.zeros(3, int)
    with ProcessPoolExecutor(
        workers,
        initializer=pendulum.init,
        initargs=(kit,),
        mp_context=mp.get_context("fork"),
    ) as pool:
        for mask, m, totals, blocks in pool.map(pendulum.batch, jobs):
            n += m
            counts += totals
            for name, b in zip(pendulum.SETS[:2], blocks, strict=True):
                if b is not None:
                    g, v, num = b
                    equinox.add(
                        eq,
                        [(k,) for k in (0, *mask)],
                        name,
                        (g.astype(float), v.astype(float), num),
                    )
            print(n, size, round(monotonic() - start, 2), flush=True)
    require(n == size and counts[0] == 13 * n, "Missing examples")
    errors = []
    for k in range(1, 6):
        fit = pendulum.solve(eq[k,])["both.oriented"]
        error = np.max(np.abs(models[k,]["both.oriented"] - fit))
        require(error < 1e-7, "Archived fold could not be reproduced")
        errors.append(float(error))
    gram, rhs, total = (
        x + y for x, y in zip(eq[0,]["measured"], eq[0,]["search"], strict=True)
    )
    path = out / "training.npz"
    np.savez_compressed(path, gram=gram, rhs=rhs)
    write(
        out / "manifest.json",
        dict(
            provenance=proof,
            dimensions=libration.WIDTH,
            hash=sha(path),
            cases=size,
            observations=counts.tolist(),
            axes=int(total),
            errors=errors,
            seconds=monotonic() - start,
        ),
    )
    print(size, counts.tolist(), total, max(errors), flush=True)


def read(t, base):
    root = base / "sandglass"
    file = root / "training.npz"
    meta = load(root / "manifest.json")
    _, _, _, stamp = pendulum.source(t, base)
    _, _, reference = pendulum.read(t, base, base / "pendulum.json")
    require(
        meta["provenance"]
        == dict(
            training=t.provenance(),
            inputs=stamp,
            source=sha(__file__),
            reference=reference,
        )
        and meta["cases"] == len(t.ids)
        and len(meta["errors"]) == 5
        and max(meta["errors"]) < 1.0e-7
        and meta["hash"] == sha(file)
        and meta["dimensions"] == libration.WIDTH,
        "Unverified motion statistics",
    )
    with np.load(file, allow_pickle=False) as a:
        gram, b = a["gram"], a["rhs"]
    require(
        gram.shape == (libration.WIDTH, libration.WIDTH)
        and np.isfinite(gram).all()
        and b.shape == (libration.WIDTH,)
        and np.isfinite(b).all()
        and np.allclose(gram, gram.T)
        and meta["axes"] > 0,
        "Invalid normal equations",
    )
    return (gram, b, meta["axes"]), digest(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
