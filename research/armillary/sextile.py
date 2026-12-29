"""Refit the six shared orientation scores under each original exclusion.

This check reads the same inner fitting labels as the original models.
It compares coefficients and cannot release any predictions.
"""

from argparse import ArgumentParser
from pathlib import Path
from research.tributary.kit import Training, digest, sha, write
from research.armillary import (
    bezel,
    castor,
    enceladus,
    gnomon,
    gloaming,
    kepler,
    pleiades,
    samples,
)
from research.armillary.samples import require
from dataclasses import replace
import numpy as np
from time import monotonic


def data(t, base):
    s, x, raw, _, proof = enceladus.setup(t, base)
    before, _, stamp = gnomon.read(t, base)
    y, _, labels = gloaming.labels(
        base, base / "gloaming", before, samples.read(t, base / "cache")
    )
    require(digest(before.header) == digest(s.header), "Mismatched positions")
    return s, x, raw, y, dict(**proof, measurements=stamp, labels_before=labels)


def coefficients(s, x, raw, y, rows, third):
    require(
        len(rows) == len(np.unique(s.case[rows]))
        and len(rows) > 0
        and np.all(s.held[rows] == s.held[rows[0]]),
        "Repeated query or mixed types of exclusion",
    )
    slots = tuple(range(5))
    values = replace(s, x=x, y=y)
    examples = bezel.comparisons(values, rows, slots, "first")
    balance = bezel.train_model(values, examples, np.arange(329), 0.04)
    grid = s.grid[rows, :9]
    keep, q = pleiades.targets(s.d[grid], s.y[grid], grid >= 0, "soft")
    features, legal = pleiades.design(s, x, raw, rows[keep], 9, True)
    w = np.ones(len(features))
    teacher = pleiades.solve(features, legal, q, w, False)[0]
    compact = enceladus.fit(features, legal, q, balance, teacher)
    result = dict(balance=balance, smooth=teacher, compact=compact)
    if third:
        result["kepler"] = kepler.solve(s, raw, x, rows, 5, "first", 0, "learned")[0]
    return result


def compare(t, base, third=True):
    start = monotonic()
    _, params, linked = castor.weights(t, base)
    s, x, raw, y, proof = data(t, base)
    print("Verified inputs", round(monotonic() - start, 2), flush=True)
    checks = {}
    for k in range(1, 6):
        rows, _ = s.split(k)
        m = coefficients(s, x, raw, y, rows, third)
        ref = params[str(k)]
        prior = ref["model"]["selector"]
        pairs = [(m["balance"], prior), (m["smooth"], ref["teacher"])]
        if third:
            pairs.append((m["kepler"], ref["kepler"]))
        for name, head in m["compact"].items():
            v = enceladus.expand(name, head, np.array(prior))
            pairs.append((v, ref["small"][name]))
        errors = [float(np.max(abs(a - b))) for a, b in pairs]
        print(k, errors, round(monotonic() - start, 1), flush=True)
        require(
            np.isfinite(errors).all() and max(errors) < 1e-7,
            "Did not reproduce an archived exclusion",
        )
        checks[str(k)] = errors
    names = ["balance", "smooth", *(["kepler"] if third else []), *enceladus.BUDGET]
    return dict(
        checks=checks,
        models=names,
        source=proof,
        inputs=linked,
        code=sha(__file__),
        training=t.provenance(),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    with Training(a.kit) as train:
        write(a.out, compare(train, a.base))
