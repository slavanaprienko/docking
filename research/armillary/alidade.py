"""Alidade. Fit empirical potentials in all 15 training partitions.

This extension of Truss keeps its original training stream, loss and
regularization on common terms. Each new measurement belongs to a named
block with its own regularization. No placement or label is optimized here.
"""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np

from research.keystone.truss import fit_score, project
from research.rapids import current, loom
from research.tributary.kit import Training, digest, load, sha, write
from . import capsule, equinox, horizon, lumen
from .samples import require


CORE = 609
PENALTIES = (0.01, 0.05)


def specs(family):
    names = {}
    for name, group in family.columns().items():
        require(
            len(group)
            and np.array_equal(np.unique(group), group)
            and group[0] >= 0
            and group[-1] < family.width,
            "Invalid additional terms",
        )
        for reg in PENALTIES:
            names[f"{name}.{reg:g}"] = np.r_[np.arange(CORE), CORE + group], reg
    return names


def design(data, more):
    x = project(data["x"].T.copy())
    require(len(more) == len(x) and np.isfinite(more).all(), "Wrong number of terms")
    return np.column_stack([x, more])


def evidence(t, base, family):
    _, rows, labels, reference, control = equinox.verified(
        t, base, base / "equinox.json"
    )
    extra, source = horizon.verify(t, base, family)
    stamp = dict(
        control=control,
        extra=source,
        data=t.provenance(),
        code=sha(__file__),
        solver=sha(lumen.__file__),
        objective=sha(current.__file__),
    )
    return rows, labels, reference, extra, stamp


def fit(kit, base, model, family=horizon.Rings):
    start = monotonic()
    with Training(kit) as t:
        rows, labels, reference, extra, stamp = evidence(t, base, family)

        def one(j):
            raw = capsule.get(base / "orrery", rows[j])
            full = capsule.get(base / family.name, extra[j])["features"]
            target = capsule.get(base / "quadrant", labels[j])
            a, b = raw["counts"][:2]
            sub = slice(a, a + b)
            x = design(raw, full)[sub]
            d = target["d"][sub]
            row = loom.Alternative(
                x, target["y"], t.data.rows[t.ids[j]]["weight"], d, None
            )
            require(
                x.shape == (b, CORE + family.width) and b == len(row.y) == len(d),
                "Wrong fitting block",
            )
            yield current.preference(row, x, d)

        eq = equinox.fit_blocks(t, one)
        entries = {}
        blocks = specs(family)
        for pair in equinox.KEYS:
            g, b, unit = eq[pair]["reach"]
            gram, rhs = g / unit, b[:, 1] / unit
            check = fit_score(gram[:CORE, :CORE], rhs[:CORE])
            error = float(np.max(abs(check - reference[pair][0]["reach"])))
            require(error < 1.0e-5, "Control energy changed")
            train, held = equinox.split(t, pair)
            entries[equinox.key(pair)] = dict(
                train=digest(train),
                held=digest(held),
                error=error,
                weights={
                    k: lumen.refit(gram, rhs, cols, reg).tolist()
                    for k, (cols, reg) in blocks.items()
                },
            )
            print(equinox.key(pair), error, round(monotonic() - start, 1), flush=True)
        write(model, dict(source=stamp, models=entries, sealed=digest(entries)))


def read(t, base, model, family=horizon.Rings):
    rows, labels, original, extra, stamp = evidence(t, base, family)
    book = load(model)
    blocks = specs(family)
    data = book["models"]
    require(
        book["source"] == stamp
        and digest(data) == book["sealed"]
        and len(data) == len(equinox.KEYS),
        "Unverified empirical fit",
    )
    matrices = {}
    names = ["reach", *sorted(blocks)]
    counts = {k: len(cols) for k, (cols, _) in blocks.items()}
    for pair in equinox.KEYS:
        train, held = equinox.split(t, pair)
        m = data[equinox.key(pair)]
        require(
            m["train"] == digest(train)
            and m["held"] == digest(held)
            and 0 <= m["error"] < 1.0e-5
            and set(m["weights"]) == set(blocks),
            "Fit used different cases",
        )
        beta = np.zeros((CORE + family.width, len(blocks)))
        for j, key in enumerate(names[1:]):
            cols = blocks[key][0]
            require(len(m["weights"][key]) == len(cols), "Wrong fitted dimensions")
            beta[cols, j] = m["weights"][key]
        require(np.isfinite(beta).all(), "Nonfinite fit")
        matrices[pair] = (original[pair][0]["reach"], beta, original[pair][1])
    return rows, labels, extra, matrices, names, counts, digest(book)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "model"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
