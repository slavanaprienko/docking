"""Capella. Select a second set of starting structures without protein contacts."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np

from docking.keystone import folio, origami
from docking.tributary import chemistry
from research.tributary.kit import Training, load, write, digest, sha
from research.tributary.sample import packet, machine
from . import capsule, castor, pollux
from .samples import require

SEED = 46091


def additional(system, baseline, first):
    refs = {**baseline, **{"alternative." + k: v for k, v in first.items()}}
    candidates, reason = folio.embed(system, count=24, seed=SEED)
    second, n = pollux.choose(system, refs, candidates)
    if n == 0 or all(
        np.array_equal(second[k], baseline[role])
        for k, (role, _) in pollux.REPEAT.items()
    ):
        reuse = "r"
    elif all(np.array_equal(v, first[k]) for k, v in second.items()):
        reuse = "c"
    else:
        reuse = ""
    return second, n, len(candidates), reason, reuse


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    start = monotonic()
    out, ctrl, params, previous = _ctx
    s = chemistry.prepare(*_t.inputs(_t.ids[i]))
    k = ctrl["member"][i]
    baseline, _ = origami.choose(s)
    pool, kind = folio.embed(s, count=24, seed=25147)
    first, m = pollux.choose(s, baseline, pool)
    r = previous[i]
    require(
        r["index"] == i
        and r["fold"] == k
        and m == r["shapes"]
        and len(pool) == r["embedded"]
        and kind == r["method"],
        "Original conformer generation changed",
    )
    embedding = monotonic()
    chosen, n, count, method, reuse = additional(s, baseline, first)
    ready = monotonic()
    data = {"reuse": np.asarray(int(reuse == "c"), np.int8)}
    if not reuse:
        frame, second, _, _ = castor.make(s, k, ctrl, params)
        data = pollux.make(frame, second, chosen, pollux.EXTRA, ctrl["terms"])
    duration = monotonic()
    stored = capsule.put(out, i, **data)
    return dict(
        **stored,
        fold=k,
        previous=m,
        shapes=n,
        embedded=count,
        method=method,
        reuse=reuse,
        positions=0 if reuse else int(data["counts"].sum()),
        prepare=embedding - start,
        embedding=ready - embedding,
        search=duration - ready,
        seconds=monotonic() - start,
    )


def run(kit, base, out, workers, pilot, resume):
    global _ctx
    start = monotonic()
    with Training(kit) as t:
        (ctrl, params, _, previous), proof = pollux.read(t, base)
        n = pilot or len(t.ids)
        require(0 < n <= len(t.ids) and workers > 0, "Bad sample")
        order = sorted(range(n), key=lambda i: -len(t.inputs(t.ids[i])[1]))
    _ctx = out, ctrl, params, previous
    header = dict(
        source=sha(__file__), prior=proof, seed=SEED, environment=machine(), pilot=pilot
    )
    if resume:
        require(
            load(out / "start.json") == header and not (out / "manifest.json").exists(),
            "Different setup",
        )
    else:
        out.mkdir(exist_ok=False)
        (out / "complete").mkdir()
        write(out / "start.json", header)
    completed = {}
    for i in order:
        path = out / "complete" / f"{i:05d}.json"
        if path.is_file():
            row = load(path)
            require(
                row["index"] == i and row["fold"] == ctrl["member"][i], "Wrong search"
            )
            capsule.get(out, row)
            completed[i] = row
        else:
            require(not capsule.filename(out, i).exists(), f"Uncommitted record {i}")
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        jobs = [pool.submit(one, i) for i in order if i not in completed]
        for job in as_completed(jobs):
            row = job.result()
            i = row["index"]
            write(out / "complete" / f"{i:05d}.json", row)
            completed[i] = row
            j = len(completed)
            if j in (1, 10, n) or j % 100 == 0:
                print(
                    j,
                    n,
                    sum(x["positions"] for x in completed.values()),
                    sum(bool(x["reuse"]) for x in completed.values()),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    rows = [completed[i] for i in range(n)]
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
    args, stamp = pollux.read(t, base)
    book = load(base / "capella/manifest.json")
    rows = book["rows"]
    require(
        book["source"] == sha(__file__)
        and book["prior"] == stamp
        and book["seed"] == SEED
        and not book["pilot"]
        and book["frozen"] == digest(rows)
        and len(rows) == len(t.ids)
        and all(
            r["index"] == j
            and r["fold"] == q["fold"]
            and r["previous"] == q["shapes"]
            and 0 <= r["shapes"] <= min(6, r["embedded"])
            and r["reuse"] in ("r", "c", "")
            and bool(r["reuse"]) == (r["positions"] == 0)
            for j, (r, q) in enumerate(zip(rows, args[-1], strict=True))
        ),
        "Changed alternative searches",
    )
    return (*args, rows), digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for item in ("kit", "base", "out"):
        p.add_argument(item, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    run(**vars(p.parse_args()))
