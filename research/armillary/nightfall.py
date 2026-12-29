"""Fit the complementary placement energy for all five single and ten double exclusions."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic
import numpy as np

from research.tributary.kit import Training, load, write, digest, sha
from . import equinox, pendulum, syzygy, castor
from .samples import require


def data(t, base):
    raw, labels, reg, forces, source = syzygy.inputs(t, base)
    ctrl, params, proof = castor.weights(t, base)
    return (
        raw,
        labels,
        reg,
        forces,
        ctrl,
        params,
        dict(source=source, shared=proof, fit=sha(__file__)),
    )


def run(kit, base, out, workers):
    start = monotonic()
    with Training(kit) as t:
        raw, labels, _, forces, _, params, proof = data(t, base)
        syzygy._rank = (
            base,
            raw,
            labels,
            np.array([t.data.rows[k]["weight"] for k in t.ids]),
        )
        memberships = equinox.memberships(t)
        jobs = [
            (mask, ids[i : i + 64])
            for mask, ids in memberships.items()
            for i in range(0, len(ids), 64)
        ]
        expected = {key: equinox.split(t, key) for key in equinox.KEYS}
    eq = {pair: {} for pair in equinox.KEYS}
    seen = {k: 0 for k in eq}
    total = 0
    with ProcessPoolExecutor(
        workers,
        initializer=pendulum.init,
        initargs=(kit,),
        mp_context=mp.get_context("fork"),
    ) as pool:
        for mask, count, info in pool.map(syzygy.ranking, jobs):
            pairs = [pair for pair in eq if set(pair) <= set(mask)]
            equinox.add(eq, pairs, "rank", info)
            total += count
            for pair in pairs:
                seen[pair] += count
            if total % 500 < count:
                print(total, round(monotonic() - start, 1), flush=True)
    records = {}
    for pair, (train, held) in expected.items():
        require(seen[pair] == len(train), "Missing observations")
        g, b, w = eq[pair]["rank"]
        prior = forces[pair]["both.oriented"]
        result, scale = syzygy.line(g / w, b[:, 1] / w, prior)
        same = None
        if len(pair) == 1:
            old = params[str(pair[0])]["second"]
            same = float(np.max(np.abs(result - old)))
            require(same < 1e-8, "Changed complementary score")
        records[equinox.key(pair)] = dict(
            train=digest(train),
            check=digest(held),
            n=len(train),
            score=result[:609].tolist(),
            coefficient=scale,
            error=same,
        )
    write(
        out,
        dict(
            proof=proof,
            parameters=records,
            seal=digest(records),
            seconds=monotonic() - start,
        ),
    )
    print(
        len(records),
        max(r["error"] for r in records.values() if r["error"] is not None),
    )


def read(t, base):
    raw, _, reg, forces, ctrl, params, source = data(t, base)
    book = load(base / "nightfall.json")
    models = book["parameters"]
    require(
        book["proof"] == source
        and book["seal"] == digest(models)
        and len(models) == len(equinox.KEYS),
        "Changed placements",
    )
    coefficients = {}
    for pair in equinox.KEYS:
        row = models[equinox.key(pair)]
        train, check = equinox.split(t, pair)
        energy, force = reg[pair]
        beta = forces[pair]["both.oriented"]
        other = np.r_[row["score"], row["coefficient"] * beta]
        require(
            row["train"] == digest(train)
            and row["check"] == digest(check)
            and row["n"] == len(train)
            and other.shape == (2553,)
            and np.isfinite(other).all(),
            "Missing exclusion",
        )
        if len(pair) == 1:
            require(
                row["error"] < 1e-8
                and np.allclose(
                    other, params[str(pair[0])]["second"], rtol=0, atol=1.0e-8
                ),
                "Invalid single exclusion",
            )
        coefficients[pair] = (energy["reach"], force, beta, other)
    return raw, ctrl, params, coefficients, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
