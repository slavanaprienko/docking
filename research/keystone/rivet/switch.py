"""Can changing the reluctance to replace the incumbent fix the remaining misses?

Reconstruct the archived three-search Optic scores without fitting. Retain the
best challenger, remove only the switch intercept, and fix both predictions
before reading physical outcomes. The two and five-choice ceilings use labels.
"""

import argparse
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, load, digest, sha, write
from research.tributary.sample import read_case
from research.rapids import compare
from .. import braid, sheet, sight, faultline, impact


def ranks(features, weights, offset):
    v = np.asarray(features[:5], float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("Expected a finite list")
    z = (v - v[0]) @ weights
    best = int(z.argmax())
    challenger = int(z[1:].argmax() + 1) if len(z) > 1 else 0
    z[1:] += offset
    return int(z.argmax()), best, challenger


def selections(t, root, choices):
    folder, meta, rows, *_ = braid.read(t, root)
    data, model, cert = sight.read(t, root)
    candidate = load(choices)
    if (
        candidate["roster"] != digest(t.ids)
        or candidate["reference"]["poses"] != digest(meta)
        or candidate["models"] != digest(candidate["predictions"])
    ):
        raise ValueError("Selector commitments changed")
    fitted = candidate["predictions"]["optic"]
    original = data["predictions"]["mixed-duel-5"]["choice"]
    params = fitted["folds"]
    if original != fitted["choices"] or any(
        set(z) - set(["switch", *meta["names"]]) for z in params.values()
    ):
        raise ValueError("Unrecognized scoring terms")
    scores = {}
    for k, v in params.items():
        scores[int(k)] = (
            np.asarray([v.get(n, 0.0) for n in meta["names"]]),
            v["switch"],
        )
    decisions = []
    for j, r in enumerate(rows):
        block = read_case(folder, r)
        key = r["fold"]
        features = block["x"][block["outer"] == key]
        choice = ranks(features, *scores[key])
        if len(features) != data["size"][j] or choice[0] != original[j]:
            raise ValueError("Wrong archived ranking")
        decisions.append(choice)
    return data, model, cert, decisions


def run(kit, root, choices, out):
    if out.exists():
        raise FileExistsError(out)
    with Training(kit) as t:
        data, model, cert, decisions = selections(t, root, choices)
        published, free, second = np.array(decisions).T
        sizes = np.array(data["size"])
        start = np.cumsum(np.r_[0, sizes[:-1]])
        truth, _, proof = sight.truth(
            t, root, model, start, sizes, np.array(data["rmsd"])
        )
        rank = np.arange(len(truth)) - np.repeat(start, sizes)
        incumbent = truth[start]
        first = truth[start + published]
        unpenalized = truth[start + free]
        two = incumbent | truth[start + second]
        five = np.logical_or.reduceat(truth & (rank < 5), start)
        nine = np.logical_or.reduceat(truth, start)
        if np.any(((first | unpenalized) & ~two) | (two & ~five) | (five & ~nine)):
            raise ValueError("Inconsistent oracle nesting")
        meta = load(root / "faultline.json")
        desc = load(root / "faultline.private.json")
        decision = load(root / "decision.json")
        approved = load(Path(__file__).parents[1] / "evidence/decision.json")
        if (
            meta["source"] != sha(faultline.__file__)
            or meta["rows"] != digest(desc)
            or [d["id"] for d in desc] != t.ids
            or decision != approved
        ):
            raise ValueError("Unverified control")

        def read_hit(folder, method, stamp):
            ledger, _ = compare.checked(t, root / folder, None, expected=stamp)
            if [row["id"] for row in ledger] != t.ids:
                raise ValueError("Unmatched prediction")
            return np.array([row["evaluations"][method]["hit"] for row in ledger], bool)

        truss = read_hit("truss-pb", "truss", decision["scores"]["truss"]["score"])
        jade = read_hit("paired-pb", "wick", decision["control"])
        sets = {
            "all": np.ones(len(sizes), bool),
            "small": np.array([r["inputs"]["heavy"] == 0 for r in desc]),
            "positive": np.array([r["inputs"]["charge"] > 0 for r in desc]),
            "flexible": np.array([r["inputs"]["rotors"] >= 3 for r in desc]),
            "truss_miss": ~truss,
            "lost": jade & ~truss,
        }
        results = {}
        for task, (idx, g, _) in sheet.masks(t).items():
            part = {}
            for k, mask in sets.items():
                ids = idx[mask[idx]]
                groups = g[mask[idx]]
                if not len(ids):
                    continue
                part[k] = dict(
                    **impact.contrasts(first[ids], unpenalized[ids], groups),
                    changed=int((free[ids] != published[ids]).sum()),
                    replaced=int((published[ids] > 0).sum()),
                    incumbent=int(incumbent[ids].sum()),
                    two=int(two[ids].sum()),
                    five=int(five[ids].sum()),
                    nine=int(nine[ids].sum()),
                )

            def count(x):
                return np.bincount(g, weights=x[idx]).astype(int)

            counts = np.column_stack(
                (
                    np.bincount(g),
                    *[
                        count(z)
                        for z in (
                            incumbent,
                            first,
                            unpenalized,
                            unpenalized & ~first,
                            first & ~unpenalized,
                            two,
                            five,
                            nine,
                        )
                    ],
                )
            )
            results[task] = dict(parts=part, groups=counts.tolist())
            print(task, part["all"])
        write(
            out,
            dict(
                program=sha(__file__),
                source=cert["models"],
                decision=digest(decision),
                role="train",
                physical=digest(proof),
                choices=digest(decisions),
                tasks=results,
                columns=[
                    "n",
                    "incumbent",
                    "optic",
                    "zero",
                    "gain",
                    "loss",
                    "two",
                    "five",
                    "nine",
                ],
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "root", "choices", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
