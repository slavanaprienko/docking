"""Recount a local correction and freeze the prespecified physical comparison."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from research.keystone import sheet
from research.tributary.kit import Training, digest, load, sha, write
from . import capsule, daybreak, ruler, sunline, verify
from .samples import require


def summarize(t, book, d):
    masks = sheet.masks(t)
    names = book["names"]
    at = names.index(book["baseline"])
    require(
        d.shape == (len(t.ids), len(names)) and np.isfinite(d).all() and d.min() >= 0,
        "Incorrect distances",
    )
    control = d[:, at] <= 2
    results = {
        n: verify.measure(masks, control, r <= 2, r <= 1)
        for n, r in zip(names, d.T, strict=True)
    }
    sizes = {k: v for k, v in book["models"].items() if k != names[at]}
    decisions = {
        "vote.reach": results[names[at]],
        **{"vote." + k: results[k] for k in sizes},
    }
    keep = sunline.advance(decisions, sizes)
    for n, record in results.items():
        r = record["cross"]
        change = r["against_truss"]
        print(
            n,
            r["hits"],
            r["within_1"],
            f"{r['group']:.3%}",
            change["gains"],
            change["losses"],
            change["folds_up"],
        )
    print("Physical comparison", keep, flush=True)
    return (
        results,
        keep,
        {
            k: np.column_stack([np.bincount(g), fold]).tolist()
            for k, (_, g, fold) in masks.items()
        },
    )


def subset(source, out, book, report):
    selected = report["selected"]
    names = [book["baseline"], *selected]
    ix = [book["names"].index(n) for n in names]
    out.mkdir(exist_ok=False)
    records = []
    for row in book["rows"]:
        xyz = capsule.get(source, row)["xyz"]
        data = capsule.put(out, row["index"], xyz=xyz[ix])
        # Daybreak schedules the longest prediction jobs first. Keep the
        # original batch duration only for ordering, never as a model timing.
        records.append(
            dict(**data, fold=row["fold"], positions=len(names), seconds=row["seconds"])
        )
    write(
        out / "manifest.json",
        dict(
            source=sha(__file__),
            training=book["training"],
            control=book["control"],
            comparison=digest(report),
            predictions=digest(book),
            names=names,
            models={n: book["models"][n] for n in names},
            baseline=names[0],
            rows=records,
            frozen=digest(records),
        ),
    )


def run(kit, base, source, dist, report, out):
    with Training(kit) as t:
        book, stamp = daybreak.check(t, base, source)
        meta = load(dist / "manifest.json")
        path = dist / "distance.npy"
        require(
            meta["source"] == stamp
            and meta["code"] == sha(ruler.__file__)
            and meta["values"] == sha(path),
            "Unverified geometry",
        )
        d = np.load(path, allow_pickle=False)
        results, selected, groups = summarize(t, book, d)
    record = dict(
        source=sha(__file__),
        geometry=digest(meta),
        models=book["models"],
        results=results,
        groups=groups,
        selected=selected,
    )
    write(report, record)
    if out and selected:
        subset(source, out, book, record)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "source", "dist", "report"):
        p.add_argument(k, type=Path)
    p.add_argument("--out", type=Path)
    run(**vars(p.parse_args()))
