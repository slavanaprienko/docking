"""Saros. Six matched search budgets, each with two ways to find orientations."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import softmax

from docking.keystone import dovetail
from docking.rapids import ford
from docking.tributary import chemistry
from research.tributary.kit import Training, write, digest, sha, load
from research.tributary.sample import packet
from . import (
    capsule,
    cassini,
    castor,
    constellation,
    ephemeris,
    horologe,
    kepler,
    pollux,
    rhea,
    titan,
)
from .samples import require


BLOCKS = ("o", "r", "c", "or", "oc", "orc")
# An exclusive count per deployed path. The flow paths require two empirical
# scores. The first paths only need one, even when evaluated together.
HEADS = {
    "agree": 3631,
    "smooth": 3301,
    "majority": 3989,
    "flow": 3883,
    "flow9": 3911,
    "residual": 4094,
    "planes": 4096,
    "physical": 4057,
}


def recover(blocks):
    xyz = np.concatenate([b["xyz"] for b in blocks])
    x = np.concatenate([b["x"].T for b in blocks])
    streams = np.concatenate(
        [np.repeat(np.arange(6), b["counts"])[b["ids"]] for b in blocks]
    )
    scores = np.concatenate([b["scores"] for b in blocks], axis=1)
    ix = np.cumsum([0] + [b["scores"].shape[1] for b in blocks])
    ids = np.concatenate([k + b["ids"] for k, b in zip(ix[:-1], blocks, strict=True)])
    z = scores[:, ids]
    take = castor.lists(z)
    require(np.array_equal(ids[take], castor.lists(scores)), "Lost an orientation")
    scale = np.maximum(0.05, np.std(scores, axis=1))
    return xyz, x, streams, z, take, scale


def states(frame, second, blocks):
    xyz, x, streams, scores, selected, scale = recover(blocks)
    a = selected[0]
    ref = scores[0]
    modes = ford.Modes(
        xyz[a],
        a,
        (ref[a] - ref[a[0]]) / scale[0],
        ford.pair_distances(xyz[a], frame.system.symmetry),
    )
    yield modes, x, ref, streams
    both = np.unique(selected)
    moved, last = cassini.move(frame, xyz[both], x[both])
    z, alt = cassini.all_scores(frame, moved, last, second)
    p = cassini.distribution(alt, scale[1])
    yield cassini.weighted(moved, p, frame.system.symmetry), last, z, streams[both]


def learned(frame, args, design, beta):
    modes, x, _, streams = args
    take = dovetail.regions(modes, 5)
    votes = constellation.observe(
        modes,
        x,
        frame.rank,
        streams,
        frame.potential.batch(modes.points, False)[0],
        frame.beta,
    )
    _, q, features = kepler.factors(
        votes[None].astype("f").astype(float),
        modes.d2[None, take].astype("f").astype(float),
        take[None],
        "learned",
    )
    y = kepler.perturb(features, q, beta[331:])[0][0]
    return design[:5, :331] @ beta[:331] + (y - y[0])


def decide(frame, second, heads, last, blocks):
    a, b = states(frame, second, blocks)
    old, balance, matrix, points = titan.features(frame, *a)
    p, w, _ = heads
    z = matrix[:5, :330] @ p
    smooth = matrix @ w
    third = learned(frame, a, matrix, last)
    k = horologe.decide(third, old, 1.25)
    t = horologe.decide(smooth[:5], old, 0.5)
    agree = t if t == balance else old
    majority = balance if balance in (k, t) else (t if t == k else old)
    mean = (softmax(z) + softmax(smooth[:5])) / 2
    full = (softmax(z) + softmax(third) + softmax(smooth[:5])) / 3
    votes = {
        "agree": (agree, mean),
        "smooth": (horologe.decide(smooth, old, 0.5), softmax(smooth)),
        "majority": (majority, full),
    }
    before, base, x, after = titan.features(frame, *b)
    keys = {
        "balance": "flow",
        "smooth9": "flow9",
        "agree.residual": "residual",
        "agree.planes": "planes",
        "agree.physical": "physical",
    }
    for name, j, prob, budget in rhea.choices(x, before, heads):
        if name in keys:
            require(budget == HEADS[keys[name]], "Incorrect budget")
            votes[keys[name]] = (j, prob)
    require(set(votes) == set(HEADS) and base == votes["flow"][0], "Missing head")
    summary = np.zeros((len(HEADS), 11))
    for i, name in enumerate(HEADS):
        pick, prob = votes[name]
        require(
            0 <= pick < len(prob) <= 9
            and abs(prob.sum() - 1) < 1e-8
            and np.all(prob >= 0),
            "Invalid vote",
        )
        summary[i, :2] = pick, len(prob)
        summary[i, 2 : 2 + len(prob)] = prob
    return dict(early=points, late=after, votes=summary)


def unpack(block, head):
    i = list(HEADS).index(head)
    v = block["votes"][i]
    pick, n = map(int, v[:2])
    p = v[2 : 2 + n]
    xyz = block["early" if i < 3 else "late"][:n]
    require(
        len(xyz) == n and 0 <= pick < n and abs(p.sum() - 1) < 1.0e-8,
        "Missing orientations",
    )
    return xyz, pick, p


def restore(data):
    return {
        block: {
            k[len(block) + 1 :]: v for k, v in data.items() if k.startswith(block + "_")
        }
        for block in BLOCKS
    }


def compare(frame, block, ref, expected):
    s = frame.system
    pairs = []
    for name in ("flow", "agree", "smooth", "majority"):
        x, k, p = unpack(block, name)
        pairs.append(x[k] if name == "flow" else rhea.movement(s, frame.guard, x, k, p))
    errors = np.max(np.abs(np.stack(pairs) - ref[1:]), axis=(1, 2))
    require(
        ephemeris.fingerprint(s.mol, ref[0]) == expected
        and errors.max() < 1.0e-6
        and all(
            ephemeris.fingerprint(s.mol, u) == ephemeris.fingerprint(s.mol, v)
            for u, v in zip(pairs, ref[1:], strict=True)
        ),
        f"Changed original predictions {errors}",
    )
    return errors.tolist()


def prepare(frame, secondary, heads, beta, original, extra, shared, expected):
    pools = {"o": original}
    for code in "rc":
        pools[code] = {key[1:]: v for key, v in extra.items() if key.startswith(code)}
    if shared:
        require(
            all(np.array_equal(v, pools["r"][k]) for k, v in pools["c"].items()),
            "Inconsistent shared searches",
        )
    out = {}
    cache = {}
    for name in BLOCKS:
        combo = "".join(dict.fromkeys(name.replace("c", "r") if shared else name))
        if combo not in cache:
            cache[combo] = decide(
                frame, secondary, heads, beta, [pools[q] for q in combo]
            )
        if name == "o":
            errors = compare(frame, cache[combo], original["control"], expected)
        for key, v in cache[combo].items():
            out[name + "_" + key] = v
    return out, errors


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    base, out, ctrl, params, raw, rows = _ctx
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    k = ctrl["member"][i]
    original = capsule.get(base / "castor", raw[i])
    extra = capsule.get(base / "pollux", rows[i])
    shared = rows[i]["shapes"] == 0
    outdata, errors = prepare(
        *castor.make(s, k, ctrl, params), original, extra, shared, ctrl["expected"][i]
    )
    saved = capsule.put(out, i, **outdata, truss=original["control"][0])
    return dict(
        **saved, fold=k, shared=shared, errors=errors, seconds=monotonic() - start
    )


def source():
    return {
        m.__name__: sha(m.__file__)
        for m in (cassini, castor, pollux, kepler, titan, constellation, rhea)
    }


def run(kit, base, out, workers):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        args, proof = pollux.read(t, base)
        size = len(t.ids)
        training = t.provenance()
    _ctx = base, out, *args
    out.mkdir(exist_ok=False)
    rows = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for n, r in enumerate(pool.map(one, range(size), chunksize=2), 1):
            rows.append(r)
            if n in (1, 10, size) or n % 100 == 0:
                print(
                    n,
                    size,
                    np.max([m["errors"] for m in rows]),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    write(
        out / "manifest.json",
        dict(
            training=training,
            control=digest(args[0]),
            parameters=HEADS,
            previous=proof,
            source=sha(__file__),
            modules=source(),
            rows=rows,
            frozen=digest(rows),
            workers=workers,
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    book = load(base / "saros/manifest.json")
    (ctrl, _, _, paired), stamp = pollux.read(t, base)
    rows = book["rows"]
    require(
        book["training"] == t.provenance()
        and book["previous"] == stamp
        and book["parameters"] == HEADS
        and book["source"] == sha(__file__)
        and book["modules"] == source()
        and book["frozen"] == digest(rows)
        and book["control"] == digest(ctrl)
        and [r["index"] for r in rows] == list(range(len(t.ids)))
        and [r["fold"] for r in rows] == ctrl["member"]
        and all(
            max(r["errors"]) < 1.0e-6 and r["shared"] == (u["shapes"] == 0)
            for r, u in zip(rows, paired, strict=True)
        ),
        "Broken ensemble control",
    )
    return ctrl, rows, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for item in ("kit", "base", "out"):
        p.add_argument(item, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
