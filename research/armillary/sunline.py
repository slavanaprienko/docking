"""Sunline. Screen and verify the unrefined spatial votes of a fitted family."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

from docking.keystone import truss
from research.tributary.kit import Training, digest, load, sha, write
from . import alidade, horizon, capsule, heliograph, eclipse, equinox
from .samples import require


def energies(raw, extra, matrix):
    original, beta, _ = matrix
    z = alidade.design(raw, extra) @ beta
    control = raw["x"].T.copy() @ truss.expand(original)
    return np.column_stack((control, z))


def one(i):
    root, folder, rows, extra, fits = _bundle
    row = rows[i]
    raw = capsule.get(root, row)
    system = SimpleNamespace(symmetry=raw["symmetry"])
    features = capsule.get(folder, extra[i])["features"]
    logits = energies(raw, features, fits[row["fold"],])
    require(np.isfinite(logits).all(), "Invalid energy")
    return np.stack([heliograph.pick(system, raw["xyz"], v) for v in logits.T])


def run(kit, base, model, out, workers, family=horizon.Rings):
    global _bundle
    start = monotonic()
    with Training(kit) as t:
        rows, _, extra, fits, names, counts, proof = alidade.read(
            t, base, model, family
        )
    _bundle = base / "orrery", base / family.name, rows, extra, fits
    out.mkdir(exist_ok=False)
    table = np.empty((len(rows), len(names), heliograph.ENTRIES), np.int32)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for i, v in enumerate(pool.map(one, range(len(rows)), chunksize=4), 1):
            table[i - 1] = v
            if i == 1 or i % 500 == 0 or i == len(rows):
                print(i, round(monotonic() - start, 2), flush=True)
    heliograph.valid(table, [r["poses"] for r in rows])
    path = out / "placements.npy"
    np.save(path, table, allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            procedure=sha(heliograph.__file__),
            models=names,
            dimensions=counts,
            fit=proof,
            choices=sha(path),
            seconds=monotonic() - start,
            workers=workers,
        ),
    )


def replay(base, rows, path, source, names, proof):
    p = path / "placements.npy"
    table = np.load(p, allow_pickle=False)
    require(
        source["choices"] == sha(p)
        and source["fit"] == proof
        and source["source"] == sha(__file__)
        and source["procedure"] == sha(heliograph.__file__)
        and source["models"] == names
        and set(source["dimensions"]) == set(names[1:])
        and len(names) == table.shape[1]
        and names[0] == "reach",
        "Unrecognized predictions",
    )
    heliograph.valid(table, [r["poses"] for r in rows])
    return table


def advance(report, sizes):
    def metrics(k):
        r = report["vote." + k]["cross"]
        return r["hits"], r["group"]

    n, p = metrics("reach")
    keys = [k for k in sizes if metrics(k)[0] > n and metrics(k)[1] > p]
    if not keys:
        return []

    def best(a):
        return min(
            keys, key=lambda k: (-metrics(k)[a], -metrics(k)[1 - a], sizes[k], k)
        )

    return list(dict.fromkeys((best(1), best(0))))


def diagnostics(t, base, labels, names, table, book, ref):
    control = load(base / "eclipse-pred.json")
    require(
        control["sealed"] == digest(control["choices"]) and control["weights"] == ref,
        "Wrong raw predictions",
    )
    distances = []
    for v, r, orig in zip(table, labels, control["choices"], strict=True):
        require(
            np.array_equal(v[0, :48], orig["picks"]["top48.reach"])
            and v[0, 48] == orig["picks"]["vote.reach"][0],
            "Control changed",
        )
        d = np.r_[capsule.get(base / "quadrant", r)["d"], np.inf][v]
        distances.append(
            np.stack(
                [
                    d[:, 0],
                    d[:, 48],
                    *(d[:, 48 : 48 + j].min(1) for j in (3, 5, 9)),
                    d[:, :48].min(1),
                ]
            )
        )
    data = np.stack(distances)
    tags = ("score", "vote", "modes3", "modes5", "modes9", "top48")
    report = eclipse.summarize(
        t,
        {
            f"{k}.{name}": data[:, i, j]
            for i, k in enumerate(tags)
            for j, name in enumerate(names)
        },
    )
    selected = advance(report, book["dimensions"])
    for k in names:
        r = report["vote." + k]["cross"]
        print(k, r["hits"], r["within_1"], f"{r['group']:.3%}", flush=True)
    print("Advancing", selected, flush=True)
    return report, selected


def score(kit, base, model, path, out):
    with Training(kit) as t:
        _, rows, labels, _, ref = equinox.verified(t, base, base / "equinox.json")
        stamp = load(path / "manifest.json")
        fit = load(model)
        require(
            fit["source"]["control"] == ref
            and fit["source"]["code"] == sha(alidade.__file__)
            and fit["source"]["data"] == t.provenance()
            and fit["sealed"] == digest(fit["models"]),
            "Unrecognized fit",
        )
        names = ["reach", *sorted(fit["models"]["1"]["weights"])]
        table = replay(base, rows, path, stamp, names, digest(fit))
        require(
            stamp["dimensions"]
            == {k: len(fit["models"]["1"]["weights"][k]) for k in names[1:]},
            "Unrecognized model sizes",
        )
        report, selected = diagnostics(t, base, labels, names, table, stamp, ref)
        write(
            out,
            dict(
                source=sha(__file__),
                predictions=digest(stamp),
                geometry=report,
                poses=sum(r["poses"] for r in rows),
                selected=selected,
            ),
        )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "model", "path"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--score", type=Path)
    a = p.parse_args()
    if a.score:
        score(a.kit, a.base, a.model, a.path, a.score)
    else:
        run(a.kit, a.base, a.model, a.path, a.workers)
