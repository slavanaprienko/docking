"""Evaluate small ensembles on a shared, chemically purged list of poses."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import softmax

from research.tributary.kit import Training, load, sha, digest
from . import analemma, bezel, kepler, libration, pleiades, sundial
from .samples import require

SHARED = 915 + libration.WIDTH
KEEP = 84
NAMES = ("balance", "kepler", "pleiades")


def recipes(n):
    require(n in (5, 9), "Unknown shortlist")
    return (
        (
            analemma,
            f"response.rings.{n}.{'first' if n == 5 else 'pair'}",
            1.25 if n == 5 else 0.5,
        ),
        (kepler, "learned.start.5.first" if n == 5 else "mean.start.9.pair", 1.25),
        (pleiades, "support.9.soft.0", 0.5),
    )


def keep(z, original, margin):
    best = z.argmax(1)
    i = np.arange(len(z))
    return np.where(z[i, best] > z[i, original] + margin, best, original)


def read(base, source, s):
    data = load(base / (Path(source.__file__).stem + ".json"))
    require(
        data["study"] == digest(s.header)
        and data["predictions"] == digest(data["choices"])
        and data["code"] == sha(source.__file__),
        "Stale decisions",
    )
    return data


def replay(t, base):
    x, raw, s, folds, evidence = pleiades.setup(t, base)
    packets = {a: read(base, a, s) for a, _, _ in recipes(5)}
    logits = {}
    old = s.choice[s.check]
    for n in (5, 9):
        for name, (expert, tag, margin) in zip(NAMES, recipes(n), strict=True):
            if (name, n) in logits:
                continue
            m = 9 if expert is pleiades else n
            model = packets[expert]["models"][tag]
            pick = packets[expert]["choices"]
            z = np.full((len(old), m), np.nan)
            for k, (allowed, _) in enumerate(folds, 1):
                _, test = s.split(k)
                weights = model["weights"][str(k)]
                beta = np.array(weights["beta"])
                require(
                    weights.get("train", weights.get("fitting")) == digest(allowed)
                    and model["count"] == SHARED + len(beta)
                    and np.isfinite(beta).all(),
                    "Ineligible expert",
                )

                idx = s.case[test]
                if expert is analemma:
                    columns = np.arange(x.shape[1])
                    require(
                        model["columns"] == columns.tolist(),
                        "Wrong Balance descriptors",
                    )
                    z[idx] = bezel.predict(
                        replace(s, x=x), test, tuple(range(m)), columns, beta
                    )
                elif expert is kepler:
                    z[idx] = kepler.predict(
                        s, raw, x, test, m, 0, tag.split(".")[0], beta
                    )
                else:
                    features, legal = pleiades.design(s, x, raw, test, m, True)
                    z[idx] = np.where(legal, features @ beta, -np.inf)
            require(
                not np.isnan(z).any()
                and np.array_equal(np.isfinite(z), s.grid[s.check, :m] >= 0)
                and np.array_equal(z.argmax(1), pick[tag])
                and np.array_equal(keep(z, old, margin), pick[f"{tag}.hold{margin:g}"]),
                "Original expert changed",
            )
            info = dict(
                tag=tag,
                margin=margin,
                width=len(beta),
                weights=digest(model["weights"]),
                code=packets[expert]["code"],
            )
            logits[name, n] = (z[:, :n], info)
            if expert is pleiades:
                logits[name, 9] = z, info
    return s, logits, evidence["source_hash"]


def combine(z, old, margins):
    """Compare only scores for the same query. Missing modes never participate."""
    e, cases, modes = z.shape
    i = np.arange(cases)
    legal = np.isfinite(z[0])
    require(
        e in (2, 3)
        and np.all(legal[:, 0])
        and not np.isnan(z).any()
        and not np.isposinf(z).any()
        and np.all(legal == np.isfinite(z))
        and margins.shape == (e,)
        and np.min(margins) > 0
        and old.shape == (cases,)
        and np.all((old >= 0) & (old < modes))
        and np.all(legal[i, old]),
        "Inconsistent candidate sets",
    )
    advantage = (z - z[:, i, old, None]) / margins[:, None, None]
    averaged = advantage.mean(0)
    yield "score", averaged.argmax(1), False
    yield "switch", keep(averaged, old, 1.0), True
    prob = softmax(z, axis=-1)
    yield "probability", prob.mean(0).argmax(1), False
    moved = z.copy()
    moved[:, i, old] += margins[:, None]
    yield "prior", softmax(moved, axis=-1).mean(0).argmax(1), True
    votes = np.stack([keep(v, old, m) for v, m in zip(z, margins, strict=True)])
    yield "unanimous", np.where(np.all(votes == votes[0], axis=0), votes[0], old), True
    if e == 3:
        a, b, c = votes
        yield (
            "majority",
            np.where((a == b) | (a == c), a, np.where(b == c, b, old)),
            True,
        )


def run(kit, base, out):
    with Training(kit) as t:
        s, values, source_hash = replay(t, base)
        old = s.choice[s.check]
        decisions = {}
        models = {}
        for n in (5, 9):
            for e in (2, 3):
                for group in combinations(NAMES, e):
                    z = np.stack([values[a, n][0] for a in group])
                    info = {a: values[a, n][1] for a in group}
                    margins = np.array([v["margin"] for v in info.values()])
                    count = SHARED + sum(v["width"] for v in info.values())
                    for rule, idx, keep_old in combine(z, old, margins):
                        name = ".".join((*group, str(n), rule))
                        decisions[name] = idx
                        budget = count + KEEP * int(keep_old)
                        require(budget <= 4096, "Over budget")
                        models[name] = dict(
                            count=budget,
                            source_hash=source_hash,
                            experts=info,
                            rule=rule,
                            original=keep_old,
                        )
        require(len(models) == 42, "Incomplete comparisons")
        sundial.save(out, s, __file__, models, decisions)
        print(len(models), len(old), max(x["count"] for x in models.values()))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
