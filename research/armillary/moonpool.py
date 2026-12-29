"""Recompute the two orientation lists from each available subset of search blocks."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree

from docking.tributary import chemistry
from research.tributary.kit import Training, load, digest, sha, write
from research.tributary.sample import packet
from . import capsule, castor, ephemeris, moonrise, pollux, saros, twilight
from .samples import require

BLOCKS = ("o", "r", "c", "or", "oc", "rc", "orc")


def unique(group, shared):
    if not set(group) <= set("orc") or len(set(group)) != len(group) or not group:
        raise ValueError("Unexpected group")
    return "".join(dict.fromkeys(group.replace("c", "r") if shared else group))


def groups(shared):
    return tuple(k for k in BLOCKS if unique(k, shared) == k)


def describe(frame, second, tree, columns, selector, parts):
    states = saros.states(frame, second, parts)
    first, flow = [twilight.describe(frame, args, columns, selector) for args in states]
    xyz = np.concatenate((first[1], flow[1]))
    table = np.concatenate((first[0], flow[0]))
    index = np.array([len(first[0]), first[2], flow[2]], np.int16)
    pair = twilight.relation(frame.system, tree, xyz).astype("f")
    require(
        table.shape == (len(xyz), 358)
        and pair.shape == (3, len(xyz), len(xyz))
        and all(0 <= pick < min(5, len(x)) for x, _, pick in (first, flow)),
        "Incomplete pooled orientations",
    )
    return dict(x=table, xyz=xyz, index=index, pair=pair)


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, ctrl, params, rows, extra = _ctx
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    k = ctrl["member"][i]
    main = capsule.get(base / "castor", rows[i])
    paired = capsule.get(base / "pollux", extra[i])
    shared = extra[i]["shapes"] == 0
    require(
        ephemeris.fingerprint(s.mol, main["control"][0]) == ctrl["expected"][i]
        and rows[i]["fold"] == extra[i]["fold"] == k,
        "Unrecognized search pool",
    )
    blocks = dict(o=main)
    for tag in "rc":
        blocks[tag] = {key[1:]: v for key, v in paired.items() if key.startswith(tag)}
    if shared:
        require(
            all(np.array_equal(x, blocks["c"][key]) for key, x in blocks["r"].items()),
            "Inconsistent fallback",
        )
    frame, second, _, _ = castor.make(s, k, ctrl, params)
    columns = params[str(k)]["model"]["columns"]
    selector = ctrl["parameters"][str(k)]["selector"]
    tree = cKDTree(s.protein[:, :3])
    arrays = {"truss": main["control"][0]}
    count = 0
    for name in groups(shared):
        data = describe(
            frame, second, tree, columns, selector, [blocks[ch] for ch in name]
        )
        count += len(data["x"])
        arrays.update({name + "_" + key: v for key, v in data.items()})
    rec = capsule.put(out, i, **arrays)
    return dict(
        **rec, fold=k, shared=shared, orientations=count, seconds=monotonic() - start
    )


def source():
    return dict(
        source=sha(__file__),
        terms=moonrise.source(),
        states=sha(saros.__file__),
        modules=saros.source(),
    )


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        args, previous = pollux.read(t, base)
        _, _, stamp = moonrise.read(t, base)
        n = len(t.ids)
    _ctx = base, out, *args
    records = []
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for j, r in enumerate(pool.map(one, range(n), chunksize=2), 1):
            records.append(r)
            if j in (1, 10, n) or j % 100 == 0:
                print(
                    j,
                    n,
                    sum(x["orientations"] for x in records),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    write(
        out / "manifest.json",
        dict(
            code=source(),
            inputs=previous,
            reference=stamp,
            rows=records,
            frozen=digest(records),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    (ctrl, params, _, extra), proof = pollux.read(t, base)
    fit, expected, weight = moonrise.read(t, base)
    book = load(base / "moonpool/manifest.json")
    rows = book["rows"]
    require(
        book["code"] == source()
        and book["inputs"] == proof
        and book["reference"] == weight
        and book["frozen"] == digest(rows)
        and [x["index"] for x in rows] == list(range(len(t.ids)))
        and [x["fold"] for x in rows] == ctrl["member"]
        and all(
            r["shared"] == (q["shapes"] == 0) for r, q in zip(rows, extra, strict=True)
        ),
        "Inconsistent search subsets",
    )
    return (ctrl, params, rows, fit, expected), digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
