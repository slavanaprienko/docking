"""Advance only improvements in both coverage and protein-group average."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from research.keystone import sheet
from research.tributary.kit import Training, sha, load, digest, write
from . import daybreak, hairspring, ruler, verify
from .samples import require


def advance(stats, baseline, eligible):
    def metrics(name):
        x = stats[name]["cross"]
        return x["hits"], x["group"], x["within_1"]

    hits, group, _ = metrics(baseline)
    candidates = [n for n in eligible if metrics(n)[0] > hits and metrics(n)[1] > group]

    def key(name, k):
        x = metrics(name)
        return -x[k], -x[1 - k], -x[2], name

    if not candidates:
        return []
    return list(dict.fromkeys(min(candidates, key=lambda n: key(n, k)) for k in (1, 0)))


def run(kit, base, source, dist, report, out, control, exclude):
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
            and d.min() >= 0
            and control in names
            and set(exclude) <= set(names),
            "Wrong distance table",
        )
        masks = sheet.masks(t)
        success = d[:, names.index("truss")] <= 2.0
        stats = {
            k: verify.measure(masks, success, v <= 2.0, v <= 1.0)
            for k, v in zip(names, d.T, strict=True)
        }
        eligible = [k for k in names if k not in ("truss", control, *exclude)]
        selected = advance(stats, control, eligible)
        for k, r in stats.items():
            v = r["cross"]
            print(
                k,
                v["hits"],
                v["within_1"],
                f"{v['group']:.4%}",
                v["against_truss"]["folds_up"],
            )
        print("Physical comparison", control, selected)
        record = dict(
            source=sha(__file__),
            geometry=digest(summary),
            models=book["models"],
            results=stats,
            selected=selected,
            baseline=control,
            excluded=exclude,
            groups={
                k: np.column_stack((np.bincount(g), fold)).tolist()
                for k, (_, g, fold) in masks.items()
            },
        )
    write(report, record)
    if out is not None and selected:
        hairspring.subset(source, out, book, record)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "source", "dist", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--control", default="base.whole")
    p.add_argument("--exclude", nargs="*", default=["rings5"])
    run(**vars(p.parse_args()))
