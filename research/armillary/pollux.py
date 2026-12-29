"""Generate the two paired extra blocks for Gemini, with no bound structure."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.keystone import folio, origami, studio, trellis, truss
from docking.tributary import chemistry
from research.tributary.kit import Training, load, write, digest, sha
from research.tributary.sample import packet, machine
from . import capsule, cassini, castor, orrery
from .samples import require

SEEDS = (1009, 2017, 3541, 4877, 6091, 7411)
REPEAT = {
    role: (form, {**config, "seed": seed})
    for (role, (form, config)), seed in zip(truss.CONFIG.items(), SEEDS, strict=True)
}
EXTRA = {role: (role, params) for role, (_, params) in REPEAT.items()}


def choose(s, baseline, pool):
    """Farthest-first other shapes, with priority for rigid fragment novelty."""
    if not pool:
        return {role: baseline[form] for role, (form, _) in REPEAT.items()}, 0
    floor = min(row[0] for row in pool)
    active = [(e, xyz - xyz.mean(0)) for e, _, xyz in pool if e <= floor + 5]
    locked = origami.locked(s)
    distances = [origami.fixed_distances(x, locked) for _, x in active]
    options = set(range(len(active)))
    low = np.full(len(active), np.inf)
    rms = np.full(len(active), np.inf)

    def register(p):
        rigid = origami.fixed_distances(p, locked)
        for i in options:
            d = (
                float(np.sqrt(np.mean((rigid - distances[i]) ** 2)))
                if len(rigid)
                else 0.0
            )
            low[i] = min(low[i], d)
            rms[i] = min(rms[i], folio.deviation(p, active[i][1], s.symmetry))

    for xyz in baseline.values():
        register(xyz)
    chosen = []
    while options and len(chosen) < len(EXTRA):

        def priority(i):
            penalty = 0.08 * (active[i][0] - floor)
            return np.log1p(6 * low[i]) + 0.4 * np.log1p(rms[i]) - penalty, -i

        take = max(options, key=priority)
        options.remove(take)
        point = active[take][1]
        chosen.append(point)
        register(point)
    # Give the first complementary shapes the longer searches. If only one
    # alternative was generated it still gets six independent random seeds.
    keys = sorted(EXTRA, key=lambda role: -EXTRA[role][1]["rounds"])
    return {key: chosen[i % len(chosen)] for i, key in enumerate(keys)}, len(chosen)


def make(frame, second, shapes, config, terms):
    s = frame.system
    xyz, x, names, pools = studio.candidates(s, shapes, config)
    columns, y = trellis.measure(s, xyz)
    x = np.column_stack((x, y))
    counts = np.array([len(p["xyz"]) for p in pools.values()], np.int32)
    require(
        truss.schema(names + columns) == terms and tuple(pools) == tuple(truss.CONFIG),
        "Unexpected schema",
    )
    scores = np.stack(cassini.all_scores(frame, xyz, x, second))
    return castor.sparse(xyz, x, counts, scores)


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    out, ctrl, params = _ctx
    k = ctrl["member"][i]
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    frame, second, _, _ = castor.make(s, k, ctrl, params)
    shapes, _ = origami.choose(s)
    a = monotonic()
    u = make(frame, second, shapes, REPEAT, ctrl["terms"])
    b = monotonic()
    pool, reason = folio.embed(s, count=24, seed=25147)
    novel, m = choose(s, shapes, pool)
    c = monotonic()
    if not m:
        require(
            all(
                np.array_equal(novel[r], shapes[f]) and EXTRA[r][1] == REPEAT[r][1]
                for r, (f, _) in REPEAT.items()
            ),
            "Unexpected fallback",
        )
        v = u
    else:
        v = make(frame, second, novel, EXTRA, ctrl["terms"])
    d = monotonic()
    arrays = {
        p + key: value for p, src in (("r", u), ("c", v)) for key, value in src.items()
    }
    rec = capsule.put(out, i, **arrays)
    return dict(
        **rec,
        fold=k,
        shapes=m,
        embedded=len(pool),
        method=reason,
        counts=[int(x["counts"].sum()) for x in (u, v)],
        retained=[len(x["ids"]) for x in (u, v)],
        shared=a - start,
        repeat=b - a,
        embedding=c - b,
        additional=d - c,
        seconds=monotonic() - start,
    )


def run(kit, base, out, workers, pilot, resume):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        ctrl, params, seal = castor.weights(t, base)
        size = pilot or len(t.ids)
        require(0 < size <= len(t.ids) and workers > 0, "Bad sample")
        order = sorted(range(size), key=lambda i: -len(t.inputs(t.ids[i])[1]))
    _ctx = out, ctrl, params
    header = dict(
        env=machine(),
        source=sha(__file__),
        original=orrery.source(),
        shared=seal,
        pilot=pilot,
        control=digest(ctrl),
    )
    if resume:
        require(
            load(out / "start.json") == header and not (out / "manifest.json").exists(),
            "Different run",
        )
    else:
        out.mkdir(exist_ok=False)
        (out / "complete").mkdir()
        write(out / "start.json", header)
    done = {}
    for i in order:
        entry = out / "complete" / f"{i:05d}.json"
        if entry.is_file():
            r = load(entry)
            require(
                r["index"] == i and r["fold"] == ctrl["member"][i],
                "Invalid completed row",
            )
            capsule.get(out, r)
            done[i] = r
        elif capsule.filename(out, i).exists():
            raise ValueError(f"Quarantine uncommitted capsule {i} before resuming")
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        jobs = [pool.submit(one, i) for i in order if i not in done]
        for job in as_completed(jobs):
            r = job.result()
            i = r["index"]
            write(out / "complete" / f"{i:05d}.json", r)
            done[i] = r
            n = len(done)
            if n in (1, 10, size) or n % 100 == 0:
                print(
                    n,
                    size,
                    sum(sum(m["counts"]) for m in done.values()),
                    sum(m["shapes"] == 0 for m in done.values()),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    rows = [done[i] for i in range(size)]
    write(
        out / "manifest.json",
        dict(
            **header,
            rows=rows,
            frozen=digest(rows),
            workers=workers,
            resumed=resume,
            seconds=monotonic() - start,
        ),
    )


def read(t, base):
    ctrl, params, raw, stamp = castor.read(t, base)
    book = load(base / "pollux/manifest.json")
    rows = book["rows"]
    require(
        book["source"] == sha(__file__)
        and book["original"] == orrery.source()
        and not book["pilot"]
        and book["control"] == digest(ctrl)
        and book["shared"] == digest(load(base / "castor/shared.json"))
        and book["frozen"] == digest(rows)
        and [r["index"] for r in rows] == list(range(len(t.ids)))
        and [r["fold"] for r in rows] == ctrl["member"],
        "Different sampling experiment",
    )
    return (ctrl, params, raw, rows), dict(replay=stamp, paired=digest(book))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for item in ("kit", "base", "out"):
        p.add_argument(item, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    run(**vars(p.parse_args()))
