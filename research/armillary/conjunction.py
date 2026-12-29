"""Advance coordinate changes relative to their own unmodified controls."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from research.keystone import sheet
from research.tributary.kit import Training, sha, load, digest, write
from . import daybreak, ecliptic, hairspring, ruler, verify
from .samples import require


def select(stats, controls):
    require(
        len(set(controls)) == len(controls)
        and set(controls) <= set(stats)
        and "truss" not in controls,
        "Unmatched controls",
    )
    options = {a: [k for k in stats if k.startswith(a + ".")] for a in controls}
    require(
        all(options.values())
        and all(
            sum(k in v for v in options.values()) == 1
            for k in set(stats) - set(controls) - {"truss"}
        ),
        "Ambiguous variants",
    )
    return [
        name
        for base, group in options.items()
        for name in ecliptic.advance(stats, base, group)
    ]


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
