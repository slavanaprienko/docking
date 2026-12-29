"""Compare a second set of conformers at fixed scoring and matched search budgets."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import softmax
from scipy.spatial import cKDTree
from docking.tributary import chemistry
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet
from . import (
    capella,
    capsule,
    castor,
    daybreak,
    ephemeris,
    horologe,
    moonbow,
    moonrise,
    rhea,
    saros,
    twilight,
)
from .samples import require

PRIMARY = ("agree", "smooth", "majority")
COMBINED = ("residual", "joint")
BUDGET = {
    **{k: saros.HEADS[k] for k in PRIMARY},
    **{k: moonrise.BUDGET[k] for k in COMBINED},
}
BLOCKS = ("orc", "od", "ocd", "orcd")


def counts():
    return {
        "truss": 999,
        **{
            head + ("" if block == "orc" else "." + block): width
            for block in BLOCKS
            for head, width in BUDGET.items()
        },
    }


def unique(keys, no_first, reuse):
    require(keys in BLOCKS and reuse in ("", "r", "c"), "Unexpected duplicate")
    keys = keys.replace("d", reuse) if reuse else keys
    if no_first:
        keys = keys.replace("c", "r")
    return "".join(letter for letter in "orcd" if letter in keys)


def control(t, base, key, heads):
    book, stamp = daybreak.check(t, base, base / key)
    at = {k: book["names"].index(k + ".orc") for k in heads}
    require(
        all(book["models"][k + ".orc"] == BUDGET[k] for k in heads), "Model changed"
    )
    return (book["rows"], at), stamp


def predict(frame, second, heads, kepler, tree, cols, selector, joint, blocks):
    a, b = saros.states(frame, second, blocks)
    first, flow = [twilight.describe(frame, args, cols, selector) for args in (a, b)]
    values, point, old = first
    matrix = values - values[:1]
    z = matrix[:5, :330] @ heads[0]
    smooth = matrix @ heads[1]
    third = saros.learned(frame, a, matrix, kepler)
    i = horologe.decide(z, old, 1.25)
    j = horologe.decide(smooth[:5], old, 0.5)
    k = horologe.decide(third, old, 1.25)
    agree = j if j == i else old
    majority = i if i in (j, k) else (j if j == k else old)
    common = softmax(z) + softmax(smooth[:5])
    choices = {
        "agree": (point[:5], agree, common / 2),
        "smooth": (point, horologe.decide(smooth, old, 0.5), softmax(smooth)),
        "majority": (
            point[:5],
            majority,
            (softmax(z) + softmax(third) + softmax(smooth[:5])) / 3,
        ),
    }
    xyz = np.concatenate((point, flow[1]))
    s = frame.system
    double = moonbow.decisions(
        s,
        dict(
            x=np.concatenate((values, flow[0])),
            xyz=xyz,
            pair=twilight.relation(s, tree, xyz).astype("f"),
            index=(len(point), old, flow[2]),
        ),
        *joint,
    )
    choices.update({key: double[key] for key in COMBINED})
    return {
        key: rhea.movement(s, frame.guard, *state) for key, state in choices.items()
    }


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, ctrl, params, orig, other, more, models, reference, names = _ctx
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    k = ctrl["member"][i]
    main = capsule.get(base / "castor", orig[i])
    alt = capsule.get(base / "pollux", other[i])
    extra = capsule.get(base / "capella", more[i])
    shared = other[i]["shapes"] == 0
    reuse = more[i]["reuse"]
    blocks = dict(o=main, d=extra)
    for letter in "rc":
        blocks[letter] = {
            key[1:]: v for key, v in alt.items() if key.startswith(letter)
        }
    if shared:
        require(
            all(np.array_equal(v, blocks["r"][key]) for key, v in blocks["c"].items()),
            "Original duplicate changed",
        )
    if reuse:
        require(
            list(extra) == ["reuse"] and int(extra["reuse"]) == int(reuse == "c"),
            "Different repeat",
        )
    else:
        require(int(extra["counts"].sum()) == more[i]["positions"], "Lost search")
    require(
        ephemeris.fingerprint(s.mol, main["control"][0]) == ctrl["expected"][i],
        "Original baseline changed",
    )
    expected = {}
    for key, (rows, ids) in reference.items():
        ref = capsule.get(base / key, rows[i])["xyz"]
        expected.update({name: ref[j] for name, j in ids.items()})
    setup = castor.make(s, k, ctrl, params)
    f = params[str(k)]
    rest = (
        cKDTree(s.protein[:, :3]),
        f["model"]["columns"],
        f["model"]["base"]["selector"],
        moonbow.models(f, models[str(k)]),
    )
    result = {"truss": main["control"][0]}
    cache = {}
    for key in BLOCKS:
        actual = unique(key, shared, reuse)
        if actual not in cache:
            cache[actual] = predict(*setup, *rest, [blocks[u] for u in actual])
        for name, x in cache[actual].items():
            if key == "orc":
                ref = expected[name]
                require(
                    np.max(abs(ref - x)) < 1e-7
                    and ephemeris.fingerprint(s.mol, x)
                    == ephemeris.fingerprint(s.mol, ref),
                    f"Changed control {i} {name}",
                )
            result[name if key == "orc" else name + "." + key] = x
    positions = np.stack(list(result.values()))
    require(list(result) == names and np.isfinite(positions).all(), "Lost comparison")
    return dict(
        **capsule.put(out, i, xyz=positions),
        fold=k,
        positions=len(result),
        seconds=monotonic() - start,
    )


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        args, inputs = capella.read(t, base)
        models, _, stamp = moonrise.read(t, base)
        controls = {}
        lineage = {}
        for key, heads in [("gemini", PRIMARY), ("moonbow", COMBINED)]:
            controls[key], lineage[key] = control(t, base, key, heads)
        n = len(t.ids)
    registry = counts()
    names = list(registry)
    require(max(registry.values()) <= 4096 and len(names) == 21, "Unexpected selectors")
    _ctx = base, out, *args, models, controls, names
    out.mkdir(exist_ok=False)
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for j, r in enumerate(pool.map(one, range(n), chunksize=2), 1):
            rows.append(r)
            if j in (1, 10, n) or j % 200 == 0:
                print(j, n, round(monotonic() - start, 2), flush=True)
    write(
        out / "manifest.json",
        dict(
            training=args[0]["data"],
            control=digest(args[0]),
            inputs=inputs,
            weights=stamp,
            reference=lineage,
            source=sha(__file__),
            models=registry,
            names=names,
            baseline="truss",
            rows=rows,
            frozen=digest(rows),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
