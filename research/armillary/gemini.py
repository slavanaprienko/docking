"""Compare early and late fusion without fitting any parameter to the new blocks."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.rapids import ford, sluice
from docking.tributary import chemistry
from research.tributary.kit import Training, digest, sha, write
from research.tributary.sample import packet
from . import capsule, ephemeris, rhea, saros
from .samples import require

RULES = ("winner", "all", "guarded")
PAIRS = ("or", "oc", "orc")


def series():
    yield "", "o"
    for name in saros.BLOCKS[1:]:
        yield "." + name, name
    for name in PAIRS:
        for rule in RULES:
            yield "." + rule + "." + name, name


def counts():
    return {
        "truss": 999,
        **{
            head + tail: size
            for head, size in saros.HEADS.items()
            for tail, _ in series()
        },
    }


def combine(d2, chosen, blocks):
    """Pool normalized independent votes. The original has deterministic tie priority."""
    weights = []
    starts = []
    offset = 0
    for pick, p in zip(chosen, blocks, strict=True):
        require(
            0 <= pick < len(p) and abs(p.sum() - 1) < 1.0e-8 and p.min() >= 0,
            "Invalid block",
        )
        w = p * 0.5
        w[pick] += 0.5
        weights.append(w)
        starts.append(offset + pick)
        offset += len(w)
    starts = np.array(starts)
    mass = np.concatenate(weights) / len(weights)
    require(
        d2.shape == (offset, offset)
        and len(chosen) in (2, 3)
        and np.isfinite(d2).all()
        and d2.min() >= 0,
        "Inconsistent distance table",
    )
    support = np.exp(-0.5 * d2 / 1.4**2) @ mass
    win = int(np.argmax(support[starts]))
    k = starts[win]
    keep = (
        win
        if np.sum(d2[k, starts] <= 4.0) >= 2 and support[k] > 1.1 * support[starts[0]]
        else 0
    )
    return win, int(np.argmax(support)), keep, mass


def consensus(system, guard, decisions, original):
    points, chosen, blocks = zip(*decisions, strict=True)
    xyz = np.concatenate(points)
    distances = ford.pair_distances(xyz, system.symmetry)
    side, pick, keep, mass = combine(distances, chosen, blocks)
    return (
        original[side],
        rhea.movement(system, guard, xyz, pick, mass),
        original[keep],
    )


def predictions(system, guard, data, shared):
    all_blocks = saros.restore(data)
    yield "truss", data["truss"]
    for head in saros.HEADS:
        states = {tag: saros.unpack(block, head) for tag, block in all_blocks.items()}
        early = {}
        late = {}
        for suffix, name in series():
            unique = "".join(dict.fromkeys(name.replace("c", "r") if shared else name))
            if name not in PAIRS or suffix == "." + name:
                if unique not in early:
                    xyz, i, p = states[unique]
                    early[unique] = (
                        xyz[i]
                        if head == "flow"
                        else rhea.movement(system, guard, xyz, i, p)
                    )
                point = early[unique]
            else:
                if unique not in late:
                    late[unique] = consensus(
                        system,
                        guard,
                        [states[k] for k in unique],
                        [early[k] for k in unique],
                    )
                point = late[unique][RULES.index(suffix.split(".")[1])]
            yield head + suffix, point


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, ctrl, rows, names = _ctx
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    data = capsule.get(base / "saros", rows[i])
    result = dict(predictions(s, sluice.Clearance(s), data, rows[i]["shared"]))
    xyz = np.stack(list(result.values()))
    require(
        list(result) == names
        and np.isfinite(xyz).all()
        and ephemeris.fingerprint(s.mol, xyz[0]) == ctrl["expected"][i],
        "Incomplete ensemble",
    )
    saved = capsule.put(out, i, xyz=xyz)
    return dict(
        **saved, positions=len(names), fold=rows[i]["fold"], seconds=monotonic() - start
    )


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        ctrl, rows, stamp = saros.read(t, base)
        training = t.provenance()
    costs = counts()
    names = list(costs)
    require(
        len(names) == 121 and max(costs.values()) <= 4096, "Bad number of proposals"
    )
    _ctx = base, out, ctrl, rows, names
    out.mkdir(exist_ok=False)
    records = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for n, r in enumerate(pool.map(one, range(len(rows)), chunksize=3), 1):
            records.append(r)
            if n in (1, 10, len(rows)) or n % 250 == 0:
                print(n, len(rows), round(monotonic() - start, 2), flush=True)
    write(
        out / "manifest.json",
        dict(
            baseline="truss",
            names=names,
            models=costs,
            training=training,
            control=digest(ctrl),
            inputs=stamp,
            source=sha(__file__),
            rows=records,
            frozen=digest(records),
            seconds=monotonic() - start,
            workers=workers,
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for item in ("kit", "base", "out"):
        p.add_argument(item, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
