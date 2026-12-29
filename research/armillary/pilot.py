"""Pilot compares a pre-search router with margins from two docking engines.

For nested supervision the two alternatives are the first poses by Jade and
the three-search surface score. Transfer to Truss is evaluated separately.
No Truss energy or pose enters training. The transfer margin variants require
the three-search diagnostics even when the final choice is Truss.
"""

import argparse
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, load, sha, digest, write
from research.keystone import choose, faultline
from .samples import COMMON, read, require


LIGAND = (
    "heavy",
    "rotors",
    "donor",
    "acceptor",
    "polar_area",
    "aromatic",
    "nonaromatic",
    "large_ring",
    "flat",
    "halogen",
    "charge",
    "positive",
    "negative",
    "symmetries",
)
POCKET = ("metal", "cofactor", "crowding", "box")
JOINT = ("size_ratio",)


def project(t, root):
    """Copy the fixed input-only measurements, excluding the diagnostic fields."""
    header = load(root / "faultline.json")
    desc = load(root / "faultline.private.json")
    require(
        header["data"] == t.provenance()
        and header["source"] == sha(faultline.__file__)
        and header["rows"] == digest(desc)
        and [v["id"] for v in desc] == t.ids,
        "Unexpected input measurements",
    )
    fields = LIGAND + POCKET + JOINT
    return np.asarray([[r["inputs"][k] for k in fields] for r in desc], float)


def margins(common, grid):
    """Only runtime score, pose support and local refinement diagnostics."""
    # Truss has no recorded list here. The two sections are three-search and Jade.
    first = grid[:, 0]
    second = np.where(grid[:, 1] >= 0, grid[:, 1], first)
    top = common[first]
    gap = top - common[second]
    return np.column_stack((top, gap, (grid >= 0).sum(1)))


def designs(desc, common, grid):
    lig = desc[:, : len(LIGAND)]
    rec = desc[:, len(LIGAND) : -1]
    a = margins(common, grid[:, :9])
    b = margins(common, grid[:, 9:18])
    pair = np.column_stack((a, b))
    return dict(
        constant=np.zeros((len(desc), 0)),
        query=lig,
        pocket=rec,
        inputs=desc,
        interaction=np.column_stack(
            (desc, (lig[:, :, None] * rec[:, None, :]).reshape(len(desc), -1))
        ),
        scores=pair,
        both=np.column_stack((pair, desc)),
    )


def useful(s, ids):
    """Labels for permitted nested examples only."""
    require(
        (ids >= 0).all() and np.isfinite(s.distance[ids]).all(),
        "Check labels unavailable",
    )
    mask = s.common[ids, COMMON.index("move.gap")] >= 0.75
    return (s.distance[ids] <= 2.0) & mask


def model(x, y, w, ridge):
    # Fold the fitted centering and scale into one intercept and raw coefficients.
    mu = np.average(x, weights=w, axis=0)
    scale = np.maximum(np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w)), 0.001)
    z = np.column_stack((np.ones(len(x)), (x - mu) / scale))
    beta = choose.logistic(z, y, w, np.r_[0.005, np.full(x.shape[1], ridge)])
    coef = beta[1:] / scale
    return np.r_[beta[0] - mu @ coef, coef]


def predict(s, des):
    proposals = {}
    for kind, x in des.items():
        for lam in (
            (0.10, 0.015)
            if kind in ("inputs", "interaction", "scores", "both")
            else (0.10,)
        ):
            name = f"{kind}-{lam:g}"
            folds = {}
            decision = np.full(len(s.check), -1, int)
            for k in range(1, 6):
                train, check = s.split(k)
                a = useful(s, s.row[train, 0])
                b = useful(s, s.row[train, 9])
                fit = train[a != b]
                target = b[a != b].astype(float)
                weights = np.sqrt(s.weight[fit])
                coeff = model(x[fit], target, weights, lam)
                decision[s.case[check]] = (x[check] @ coeff[1:] + coeff[0] > 0).astype(
                    int
                )
                folds[str(k)] = dict(n=len(target), values=coeff.tolist())
            require(
                (decision >= 0).all() and np.isfinite(coeff).all(), "Missing decision"
            )
            proposals[name] = (decision, folds)
    return proposals


def run(kit, root, cache, out):
    with Training(kit) as t:
        s = read(t, cache)
        des = designs(project(t, root)[s.case], s.common, s.row)
        study = predict(s, des)
        choices, models = {}, {}
        for name, (pref, folds) in study.items():
            needs_scores = name.startswith(("scores-", "both-"))
            for first, tag in ((0, "surface"), (18, "truss")):
                code = tag + "." + name
                choices[code] = np.where(pref, 9, first).tolist()
                n = 679 + (915 if first == 0 else 999 + 915 * needs_scores)
                models[code] = dict(
                    first=first,
                    proxy="surface",
                    scores=needs_scores,
                    folds=folds,
                    fitted=n + len(folds["1"]["values"]),
                )
            print(name, int(pref.sum()), "of", len(pref), "routed to Jade")
        write(
            out,
            dict(
                source=sha(__file__),
                cache=digest(s.certificate),
                models=models,
                predictions=digest(choices),
                choices=choices,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "cache", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
