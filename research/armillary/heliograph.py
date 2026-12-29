"""Heliograph. Apply a conditional potential before any of the 48 cuts.

Seal all geometric predictions in one process and measure them in another.
There are no eligibility labels, target distances or check outcomes in pick().
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from collections import defaultdict

import numpy as np
from docking.keystone import truss, dovetail
from docking.rapids import ford
from research.tributary.kit import Training, digest, sha, write, load
from . import apsis, capsule, eclipse, equinox, firmament
from .samples import require

# First 48 by energy, nine orientations, best mode under the model's logit scale.
ENERGY = 48
MODES = 9
LAST = ENERGY + MODES
ENTRIES = LAST + 1


def weights(t, base, models, blocks, nested=False):
    rows, labels, registry, buf, offsets, cert = apsis.evidence(t, base)
    matrices = {}
    keys = set()
    proof = {}
    for pair, (fit, field) in registry.items():
        if (len(pair) > 1) != nested:
            continue
        train, check = equinox.split(t, pair)
        group = equinox.key(pair)
        data = {}
        proof[group] = {}
        for block in blocks:
            path = models / f"{group}-{block}.json"
            record = apsis.validate(path, cert, train, check, block)
            proof[group][block] = digest(record)
            for key, model in sorted(record["results"].items()):
                b = np.array(model["coef"])
                # Also test a conservative half step. Both terms act on the
                # same observations, so combine prior to scoring one pose.
                opposite = b.copy() * 0.5
                opposite[: apsis.CORE] += (0.5 * 4.5) * fit["reach"]
                data[key] = b
                data[key + ".half"] = opposite
        keys.add(tuple(data))
        matrices[pair] = fit["reach"], data, field
    require(len(keys) == 1 and len(blocks) == len(set(blocks)), "Missing model")
    return (
        rows,
        labels,
        buf,
        offsets,
        matrices,
        dict(
            cert=cert,
            records=proof,
            code=sha(__file__),
            fold="double" if nested else "single",
        ),
    )


def components(data, span):
    """Keep original capture precision, including half-precision extra columns."""
    x = data["core"][span]
    extra = data["extra"][span].astype(np.float32)
    h = extra[:, : firmament.RADIAL].reshape(len(x), -1, 9).sum(axis=1)
    return np.column_stack((x, extra, h))


def unpack(name, beta):
    block = name.split(".")[0]
    require(len(beta) == apsis.dimensions(block), "Changed term dimensions")
    out = np.zeros(apsis.END + 9)
    out[: apsis.CORE] = beta[: apsis.CORE]
    if block == "shape":
        out[apsis.END :] = beta[apsis.CORE :]
    elif block == "environment":
        out[apsis.CORE + apsis.RADIAL : apsis.END] = beta[apsis.CORE :]
    else:
        out[apsis.CORE : len(beta)] = beta[apsis.CORE :]
    return out


def pick(sys, points, z):
    modes = ford.Modes.select(sys, points, z)
    require(len(modes.indices) == ENERGY, "Truncated placement pool")
    at = modes.indices[dovetail.regions(modes, MODES)]
    out = np.full(ENTRIES, -1, np.int32)
    out[:ENERGY] = modes.indices
    out[ENERGY : ENERGY + len(at)] = at
    # A conditional log probability has a natural inverse temperature of one.
    j = modes.expected(1.05, max(0.05, float(np.std(z)))).argmax()
    out[LAST] = modes.indices[j]
    return out


def one(i):
    root, rows, buf, offsets, matrices = _job
    record = rows[i]
    table = capsule.get(root, record)
    system = SimpleNamespace(symmetry=table["symmetry"])
    points = table["xyz"]
    reach, w = matrices[record["fold"]]
    # The control reuses the exact original coefficient multiplication order.
    z0 = table["x"].T.copy() @ truss.expand(reach)
    raw = slice(offsets[i], offsets[i + 1])
    require(
        np.array_equal(buf["runs"][i], table["counts"])
        and np.allclose(buf["core"][raw] @ reach, z0, atol=1e-8, rtol=1e-9),
        "Changed feature indexing",
    )
    z = components(buf, raw) @ w
    return np.stack([pick(system, points, v) for v in [z0, *z.T]])


def propose(kit, base, models, path, workers, blocks):
    global _job
    start = monotonic()
    with Training(kit) as t:
        rows, _, buf, offsets, fits, cert = weights(t, base, models, blocks)
    names = ["reach", *fits[(1,)][1]]
    mats = {
        k[0]: (a, np.column_stack([unpack(n, b[n]) for n in names[1:]]))
        for k, (a, b, _) in fits.items()
    }
    records = {k: len(w) for k, w in fits[(1,)][1].items()}
    path.mkdir(exist_ok=False)
    _job = base / "orrery", rows, buf, offsets, mats
    table = np.empty((len(rows), len(names), ENTRIES), np.int32)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        for i, values in enumerate(pool.map(one, range(len(rows)), chunksize=5)):
            table[i] = values
            if (i + 1) % 500 == 0:
                print(i + 1, round(monotonic() - start, 1), flush=True)
    np.save(path / "placements.npy", table, allow_pickle=False)
    write(
        path / "manifest.json",
        dict(
            source=cert,
            models=names,
            blocks=list(blocks),
            dimensions=records,
            choices=sha(path / "placements.npy"),
            elapsed=monotonic() - start,
        ),
    )


def valid(table, sizes):
    require(
        table.ndim == 3
        and table.shape[0] == len(sizes)
        and table.shape[2] == ENTRIES
        and table.dtype.kind == "i"
        and np.min(table) >= -1
        and np.all(table < np.array(sizes)[:, None, None])
        and np.all(table[:, :, : ENERGY + 1] >= 0)
        and np.all(table[:, :, LAST] >= 0)
        and np.all(np.diff(np.sort(table[:, :, :ENERGY], axis=-1), axis=-1) > 0),
        "Invalid frozen choices",
    )
    head = table[:, :, :ENERGY]
    for j in range(ENERGY, ENTRIES):
        slot = table[:, :, j]
        require(
            np.all((slot < 0) | (head == slot[:, :, None]).any(axis=2)),
            "A mode was outside the shortlist",
        )
        if ENERGY < j < LAST:
            require(
                np.all(
                    (slot < 0)
                    | (
                        (table[:, :, j - 1] >= 0)
                        & ~(table[:, :, ENERGY:j] == slot[:, :, None]).any(axis=2)
                    )
                ),
                "Duplicated or misplaced mode",
            )


def score(kit, base, models, path, out):
    with Training(kit) as t:
        stamp = load(path / "manifest.json")
        require(
            stamp["choices"] == sha(path / "placements.npy"), "Unknown prediction file"
        )
        _, rows, labels, _, book = equinox.verified(t, base, base / "equinox.json")
        fields = load(base / "firmament/manifest.json")
        cert = dict(
            data=t.provenance(),
            upstream=book,
            features=digest(fields),
            code=sha(apsis.__file__),
        )
        require(
            stamp["source"]["cert"] == cert
            and stamp["source"]["code"] == sha(__file__)
            and stamp["source"]["fold"] == "single",
            "Invalid geometry predictions",
        )
        for k in range(1, 6):
            train, check = t.folds[k - 1]
            for block in stamp["blocks"]:
                model = apsis.validate(
                    models / f"{k}-{block}.json", cert, train, check, block
                )
                require(
                    digest(model) == stamp["source"]["records"][str(k)][block],
                    "Different fit",
                )
        table = np.load(path / "placements.npy", allow_pickle=False)
        names = stamp["models"]
        valid(table, [row["poses"] for row in rows])
        require(
            names[0] == "reach" and len(names) == len(set(names)) == table.shape[1],
            "Invalid model array",
        )
        archive = load(base / "eclipse-pred.json")
        require(
            archive["weights"] == book
            and digest(archive["choices"]) == archive["sealed"],
            "Changed first-cut reference",
        )
        diagnostics = defaultdict(list)
        for v, control, r in zip(table, archive["choices"], labels, strict=True):
            previous = control["picks"]
            require(
                np.array_equal(v[0, :ENERGY], previous["top48.reach"])
                and np.array_equal(
                    v[0, ENERGY:LAST][v[0, ENERGY:LAST] >= 0],
                    previous["orientations.reach.9"],
                ),
                "Old order changed",
            )
            d = capsule.get(base / "quadrant", r)["d"]
            distances = np.r_[d, np.inf][v]
            for key, measure in [
                ("score", distances[:, 0]),
                ("vote", distances[:, ENERGY]),
                ("likelihood", distances[:, LAST]),
                ("top48", distances[:, :ENERGY].min(1)),
                *[
                    (f"modes{k}", distances[:, ENERGY : ENERGY + k].min(1))
                    for k in (3, 5, 9)
                ],
            ]:
                diagnostics[key].append(measure)
        results = {
            f"{key}.{name}": v
            for key, values in diagnostics.items()
            for name, v in zip(names, np.asarray(values).T, strict=True)
        }
        record = eclipse.summarize(t, results)
        write(
            out,
            dict(
                source=sha(__file__),
                predictions=digest(stamp),
                geometry=record,
                poses=sum(r["poses"] for r in rows),
            ),
        )
        for key, item in record.items():
            a = item["cross"]
            print(
                key,
                a["hits"],
                a["within_1"],
                f"{a['group']:.2%}",
                item["redock"]["hits"],
            )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "models", "path"):
        p.add_argument(k, type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--blocks", nargs="+", choices=apsis.BLOCKS, default=apsis.BLOCKS)
    p.add_argument("--workers", type=int, default=1)
    q = p.parse_args()
    if q.score:
        score(q.kit, q.base, q.models, q.path, q.score)
    else:
        propose(q.kit, q.base, q.models, q.path, q.workers, q.blocks)
