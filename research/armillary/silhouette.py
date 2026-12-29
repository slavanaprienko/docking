"""How much geometry changes when a correct orientation replaces a wrong one.

Compare the predicted coordinates with the highest listed successful rival.
No crystal coordinates enter this calculation. It uses the grading labels
to define pairs and therefore cannot be used to make predictions.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from research.tributary.kit import Training, digest, load, sha, write
from research.keystone import sheet
from research.rapids.compare import interval
from docking.tributary import chemistry
from . import capsule, sundial, verify
from .samples import require

LABELS = ("different_center", "different_shape", "element_swap", "similar_composition")


def pair(x, y, element):
    n = len(x)
    require(
        n > 0
        and len(element) == n
        and x.shape == y.shape == (n, 3)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Wrong shape",
    )
    cost = np.square(x[:, None, :] - y[None, :, :]).sum(2)
    match = element[:, None] == element[None, :]
    a, b = linear_sum_assignment(cost)
    c, d = linear_sum_assignment(np.where(match, cost, np.inf))
    shape = np.sqrt(cost[a, b].mean())
    typed = np.sqrt(cost[c, d].mean())
    centroid = np.linalg.norm(x.mean(0) - y.mean(0))
    displaced = 1.0 - match[a, b].mean()
    require(centroid <= shape + 1e-7 and shape <= typed + 1e-7, "Non-nested matching")
    return [centroid, shape, typed, displaced]


def summary(cohort, distances, active):
    i, g, _ = cohort
    m = distances[i]
    changes = {}
    for key, cutoff in (("tight", 1.0), ("wide", 2.0)):
        category = (m[:, :3] > cutoff).sum(1)
        counts = {}
        denominator = np.bincount(g, weights=active[i])
        for j, k in enumerate(LABELS):
            mask = (category == 3 - j) & active[i]
            num = np.bincount(g, weights=mask)
            frac = num / np.bincount(g)
            counts[k] = dict(
                n=int(num.sum()),
                groups=int((num > 0).sum()),
                rate=float(frac.mean()),
                interval=interval(frac),
            )
        require(
            sum(r["n"] for r in counts.values()) == denominator.sum(),
            "Lost comparisons",
        )
        changes[key] = counts
    return dict(
        n=int(active[i].sum()),
        groups=int((denominator > 0).sum()),
        medians=np.median(m[active[i]], axis=0).tolist(),
        results=changes,
    )


def run(kit, base, train, out):
    with Training(kit) as t:
        s = sundial.read(t, base / "early")
        hit, _, ctrl = verify.verdicts(t, s, base, train)
        meta = load(base / "azimuth/manifest.json")
        require(digest(meta) == s.header["input"], "Mismatch")
        masks = sheet.masks(t)
        active = ~ctrl & hit[:, :5].any(1)
        table = np.full((len(active), 4), np.nan)
        for i in np.flatnonzero(active):
            row = meta["rows"][i]
            a = capsule.get(base / "azimuth", row)
            p = a["xyz"][(a["origin"] == 0) & (a["fold"] == row["held"])]
            k = s.choice[s.check[i]]
            j = int(hit[i, :5].argmax())
            require(k == row["choice"] and j != k, "Inconsistent control")
            system = chemistry.prepare(*t.inputs(t.ids[i]))
            e = np.asarray([atom.GetAtomicNum() for atom in system.mol.GetAtoms()])
            table[i] = pair(p[k], p[j], e)
        report = {k: summary(v, table, active) for k, v in masks.items()}
        write(
            out,
            dict(training=digest(t.provenance()), code=sha(__file__), results=report),
        )
        for k, v in report.items():
            print(k, v["n"], v["groups"], v["medians"])
            for name, r in v["results"].items():
                print(name, {label: a["n"] for label, a in r.items()})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "train", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
