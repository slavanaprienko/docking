"""Measure only the permitted Twilight fitting lists in the pinned evaluator.

The default output has no distance for a held decision. The separate full
refit, after a release selection, uses exactly one excluded list per query.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

from rdkit import Chem, rdBase
import numpy as np
from research.rapids import channel
from research.tributary.kit import Training, load, sha, digest, write
from . import capsule


def layout(t, book):
    rows = book["rows"]
    if not (
        book["source"]["training"] == t.provenance()
        and book["source"]["source"] == sha(Path(__file__).with_name("twilight.py"))
        and book["frozen"] == digest(rows)
        and not book["pilot"]
        and [r["index"] for r in rows] == list(range(len(t.ids)))
    ):
        raise ValueError("Unverified orientation sets")
    fit = np.zeros((len(rows), 5), bool)
    held = np.zeros_like(fit)
    idx = {name: i for i, name in enumerate(t.ids)}
    for j, (train, check) in enumerate(t.folds):
        fit[[idx[x] for x in train], j] = True
        held[[idx[x] for x in check], j] = True
    if (
        np.any(held & fit)
        or np.any(held.sum(1) != 1)
        or not np.array_equal(1 + held.argmax(1), [r["fold"] for r in rows])
        or any(
            (np.flatnonzero(ok) + 1).tolist() != r["views"]
            for r, ok in zip(rows, fit | held, strict=True)
        )
    ):
        raise ValueError("Unexpected exclusions")
    return fit, held


def init(kit, folder):
    global _t, _root
    _t = Training(kit)
    _root = folder


def process(job):
    row, mask = job
    i = row["index"]
    result = np.full((5, 18), -1.0)
    if not mask.any():
        return result
    data = capsule.get(_root, row)
    k = _t.ids[i]
    q, _ = _t.targets.molecule(_t.inputs(k)[1])
    truth = Chem.MolFromMolBlock(
        _t.data.read(k, "truth.sdf").decode(), sanitize=False, removeHs=False
    )
    for j in np.flatnonzero(mask):
        points = data[str(j + 1) + "xyz"]
        result[j, : len(points)] = channel.measured(truth, q, points)
    return result


def role(t, base, decision):
    if decision is None:
        return False
    auth = load(decision)
    if not (
        auth["training"] == t.provenance()
        and auth["stage"] == "replay"
        and auth["selected"]
        and auth["selected"] == auth["qualified"][0]
        and auth["source"] == sha(Path(__file__).with_name("pennant.py"))
        and auth["control"] == digest(load(base / "ephemeris/control.json"))
    ):
        raise ValueError("A training refit requires a qualified candidate")
    return True


def run(kit, base, out, workers, decision):
    from docking_benchmarks.poses import make_evaluator

    make_evaluator()
    if rdBase.rdkitVersion != "2024.09.1":
        raise ValueError("Use the pinned scoring stack")
    start = monotonic()
    root = base / "twilight"
    book = load(root / "manifest.json")
    with Training(kit) as t:
        final = role(t, base, decision)
        mask = layout(t, book)[int(final)]
    out.mkdir(exist_ok=False)
    tasks = zip(book["rows"], mask, strict=True)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(kit, root)) as pool:
        d = np.stack(list(pool.map(process, tasks, chunksize=4)))
    expected = sum(
        r["check"] if final else r["positions"] - r["check"] for r in book["rows"]
    )
    if not (
        np.array_equal((d >= 0).any(2), mask)
        and int((d >= 0).sum()) == expected
        and np.isfinite(d).all()
    ):
        raise ValueError("Unscored orientations")
    path = out / "distance.npy"
    np.save(path, d, allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            source=digest(book),
            final=final,
            poses=expected,
            authorization=sha(decision) if decision else None,
            code=sha(__file__),
            evaluator=sha(channel.__file__),
            values=sha(path),
            seconds=monotonic() - start,
        ),
    )
    print(
        "Lists",
        int(mask.sum()),
        "orientations",
        expected,
        "seconds",
        round(monotonic() - start, 2),
    )


def read(t, base, out, decision=None):
    book = load(base / "twilight/manifest.json")
    final = role(t, base, decision)
    mask = layout(t, book)[int(final)]
    record = load(out / "manifest.json")
    path = out / "distance.npy"
    d = np.load(path, allow_pickle=False)
    if not (
        record["source"] == digest(book)
        and record["values"] == sha(path)
        and record["code"] == sha(__file__)
        and record["evaluator"] == sha(channel.__file__)
        and record["final"] == final
        and record["authorization"] == (sha(decision) if decision else None)
        and d.shape == (*mask.shape, 18)
        and np.isfinite(d).all()
        and np.all((d >= 0) | (d == -1))
        and np.array_equal((d >= 0).any(2), mask)
        and int((d >= 0).sum()) == record["poses"]
    ):
        raise ValueError("Incorrect fitting targets")
    return d, digest(record)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--decision", type=Path)
    run(**vars(p.parse_args()))
