"""Retain the training normal equations for the alternate empirical score."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np

from research.tributary.kit import Training, digest, sha, write, load
from . import cassini, equinox, pendulum, syzygy
from .samples import require


def blocks(t):
    groups = equinox.memberships(t)
    covered = {i for ids in groups.values() for i in ids}
    if len(covered) < len(t.ids):
        groups[()] = sorted(set(range(len(t.ids))) - covered)
    work = [
        (mask, ids[start : start + 64])
        for mask, ids in groups.items()
        for start in range(0, len(ids), 64)
    ]
    require(
        sorted(i for _, ix in work for i in ix) == list(range(len(t.ids))),
        "Incomplete training handoff",
    )
    return work


def provenance(t, base):
    rows, labels, registry, names, key, control = syzygy.read(
        t, base, base / "syzygy-fit.json"
    )
    forces, _, origin = pendulum.read(t, base, base / "pendulum.json")
    index = names.index(cassini.SECOND) - 1
    reference = {
        k: (registry[k][1][:, index], forces[k,]["both.oriented"]) for k in registry
    }
    stamp = dict(
        training=t.provenance(),
        rank=key,
        force=origin,
        core=control,
        method=cassini.SECOND,
        source=sha(__file__),
    )
    return rows, labels, reference, stamp


def run(kit, base, out, workers):
    start = monotonic()
    with Training(kit) as t:
        rows, labels, reference, stamp = provenance(t, base)
        syzygy._rank = (
            base,
            rows,
            labels,
            np.array([t.data.rows[key]["weight"] for key in t.ids]),
        )
        jobs = blocks(t)
        n = len(t.ids)
    out.mkdir(exist_ok=False)
    eq = {(k,): {} for k in range(6)}
    done = 0
    with ProcessPoolExecutor(
        workers,
        initializer=pendulum.init,
        initargs=(kit,),
        mp_context=mp.get_context("fork"),
    ) as pool:
        for mask, count, info in pool.map(syzygy.ranking, jobs):
            equinox.add(eq, [(k,) for k in (0, *mask)], "energy", info)
            done += count
            if done % 500 < count or done == n:
                print(done, n, round(monotonic() - start, 2), flush=True)
    require(done == n, "Incomplete moment table")
    errors = []
    for k, (expected, prior) in reference.items():
        g, b, w = eq[k,]["energy"]
        trial, _ = syzygy.line(g / w, b[:, 1] / w, prior)
        err = float(np.max(abs(trial - expected)))
        require(err < 1e-7, f"Registered second score changed in fold {k}: {err}")
        errors.append(err)
    g, b, w = eq[0,]["energy"]
    path = out / "training.npz"
    np.savez_compressed(path, gram=g, rhs=b[:, 1])
    write(
        out / "manifest.json",
        dict(
            source=stamp,
            errors=errors,
            quantity=n,
            checksum=sha(path),
            mass=w,
            seconds=monotonic() - start,
        ),
    )
    print("cases", n, "maximum fold deviation", max(errors))


def read(t, base):
    origin = provenance(t, base)[-1]
    root = base / "clepsydra"
    meta = load(root / "manifest.json")
    source = root / "training.npz"
    require(
        meta["checksum"] == sha(source)
        and len(meta["errors"]) == 5
        and max(meta["errors"]) < 1e-7
        and meta["source"] == origin
        and meta["quantity"] == len(t.ids)
        and meta["mass"] > 0,
        "Unverified ranking archive",
    )
    with np.load(source, allow_pickle=False) as data:
        g, b = data["gram"], data["rhs"]
    require(
        g.shape == (syzygy.D, syzygy.D)
        and b.shape == (syzygy.D,)
        and np.isfinite(g).all()
        and np.isfinite(b).all()
        and np.allclose(g, g.T),
        "Invalid normal equations",
    )
    return (g, b, meta["mass"]), digest(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
