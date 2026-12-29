"""Umbriel. Keep both matched leaders and all potentially eligible predictions."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from research.keystone import sheet
from research.tributary.kit import Training, sha, load, digest, write
from . import conjunction, daybreak, hairspring, ruler, verify
from .samples import require


def select(stats, controls):
    # Count every geometric success as physically valid for this upper
    # bound. Folds and confidence bounds are assessed only after checking.
    leaders = conjunction.select(stats, controls)
    for name, row in stats.items():
        r = row["cross"]
        if (
            name != "truss"
            and r["hits"] >= 2240
            and r["group"] >= 0.6725
            and r["within_1"] >= 972
            and row["redock"]["group"] >= 0.7027780818345601 - 0.02
            and name not in leaders
        ):
            leaders.append(name)
    return leaders


def run(kit, base, source, dist, report, controls, out):
    with Training(kit) as t:
        book, stamp = daybreak.check(t, base, source)
        summary = load(dist / "manifest.json")
        path = dist / "distance.npy"
        require(
            book["baseline"] == "truss"
            and summary["source"] == stamp
            and summary["values"] == sha(path)
            and summary["code"] == sha(ruler.__file__),
            "Unverified measurements",
        )
        d = np.load(path, allow_pickle=False)
        names = book["names"]
        require(
            d.shape == (len(t.ids), len(names))
            and np.isfinite(d).all()
            and d.min() >= 0,
            "Wrong distance table",
        )
        masks = sheet.masks(t)
        control = d[:, names.index("truss")] <= 2
        stats = {
            k: verify.measure(masks, control, v <= 2, v <= 1)
            for k, v in zip(names, d.T, strict=True)
        }
        chosen = select(stats, controls)
        for k, r in stats.items():
            v = r["cross"]
            print(
                k,
                v["hits"],
                v["within_1"],
                f"{v['group']:.4%}",
                v["against_truss"]["folds_up"],
            )
        print("Physical comparison", chosen)
        record = dict(
            source=sha(__file__),
            procedure=sha(conjunction.__file__),
            geometry=digest(summary),
            models=book["models"],
            results=stats,
            selected=chosen,
            controls=controls,
            groups={
                k: np.column_stack((np.bincount(g), fold)).tolist()
                for k, (_, g, fold) in masks.items()
            },
        )
    write(report, record)
    if out and chosen:
        hairspring.subset(source, out, book, record)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "source", "dist", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--controls", nargs="+", required=True)
    p.add_argument("--out", type=Path)
    run(**vars(p.parse_args()))
