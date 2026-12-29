"""Check choices over the common lists using original, externalized verdicts.

Run on the analysis machine after freezing the model's predictions. The
training worker does not need the prior verdict files to fit a selector.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from research.tributary.kit import Training, sha, digest, load, write
from research.keystone import sheet
from . import polaris, verify, outcomes, sundial
from .samples import require


def combine(t, base, jade, train, s, deep, old):
    new, strict, control = verify.verdicts(t, deep, base, train)
    start, better, proof = outcomes.assemble(t, old, jade, train)
    require(np.array_equal(control, start[:, 18]), "Different incumbent")
    rows = np.arange(len(t.ids))
    require(
        np.array_equal(strict[rows, s.choice[s.check]], better[:, 18]),
        "Strict incumbent",
    )
    hit = np.column_stack((new[:, :9], start[:, :18]))
    tight = np.column_stack((strict[:, :9], better[:, :18]))
    require(
        hit.shape == s.grid[s.check].shape
        and not np.any((s.grid[s.check] < 0) & hit)
        and not np.any(tight & ~hit),
        "Label alignment failed",
    )
    return hit, tight, control, proof


def coverage(s, old, masks, v, q, control):
    r = {}
    idx = np.arange(len(v))
    incumbent = s.choice[s.check]

    def span(name, columns):
        r[name] = verify.measure(
            masks,
            control,
            v[idx[:, None], columns].any(1),
            q[idx[:, None], columns].any(1),
        )

    def fixed(j):
        return np.full(len(v), j)

    span("winners", np.column_stack((incumbent, 9 + old.optic, fixed(18))))
    span("truss-surface-jade", np.column_stack((incumbent, fixed(9), fixed(18))))
    for n in (1, 2, 3, 5, 9):
        for name, starts in (
            ("deep", (0,)),
            ("optic", (9,)),
            ("jade", (18,)),
            ("deep-optic", (0, 9)),
            ("deep-jade", (0, 18)),
            ("optic-jade", (9, 18)),
            ("combined", (0, 9, 18)),
        ):
            cols = np.array([i + k for i in starts for k in range(n)])
            span(f"{name}.{n}", cols)
    return r


def assess(t, base, train, jade, predictions, out, include_bounds, joint):
    s, _, deep, old = polaris.study(t, base, joint=joint, features=False)
    packet = load(predictions)
    require(
        packet["study"] == digest(s.header)
        and packet["predictions"] == digest(packet["choices"])
        and set(packet["choices"]) == set(packet["models"]),
        "Unknown decision set",
    )
    picks = {k: np.asarray(v) for k, v in packet["choices"].items()}
    sundial.frozen(s, picks)
    v, q, control, proof = combine(t, base, jade, train, s, deep, old)
    masks = sheet.masks(t)
    idx = np.arange(len(t.ids))
    results = {}
    for name, slots in picks.items():
        require(
            0 < packet["models"][name]["count"] <= 4096, "Too many fitted coefficients"
        )
        r = verify.measure(masks, control, v[idx, slots], q[idx, slots])
        r["qualifies"] = bool(verify.qualify(r))
        results[name] = r
    outcomes.describe(results)
    ceilings = {}
    if include_bounds:
        ceilings = coverage(s, old, masks, v, q, control)
        print("Diagnostic ceilings only")
        outcomes.describe(ceilings)
    write(
        out,
        dict(
            source=sha(__file__),
            input=digest(packet),
            cache=digest(s.header),
            proof=proof,
            results=results,
            ceilings=ceilings,
            groups={
                k: np.column_stack((np.bincount(g), fold)).tolist()
                for k, (_, g, fold) in masks.items()
            },
        ),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "train", "jade", "predictions", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--include-bounds", action="store_true")
    p.add_argument("--joint", action="store_true")
    a = vars(p.parse_args())
    with Training(a.pop("kit")) as data:
        assess(data, **a)
