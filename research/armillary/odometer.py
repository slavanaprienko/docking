"""Count distinct searches and measure the second set of starting conformers."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np

from research.keystone import sheet
from research.tributary.kit import Training, load, write, digest, sha
from . import capella, daybreak, auriga, verify
from .samples import require


def distinct(first, extra, last):
    """Count an identical fallback only once, in the order used for inference."""
    require(
        first["index"] == extra["index"] == last["index"]
        and first["fold"] == extra["fold"] == last["fold"]
        and last["previous"] == extra["shapes"]
        and bool(last["reuse"]) == (last["positions"] == 0)
        and 0 <= last["shapes"] <= min(6, last["embedded"]),
        "Unmatched conformer sets",
    )
    positions = dict(
        o=first["poses"],
        r=extra["counts"][0],
        c=extra["counts"][1],
        d=last["positions"],
    )
    return {
        block: (len(active) * 6, sum(positions[letter] for letter in active))
        for block in auriga.BLOCKS
        for active in [auriga.unique(block, not extra["shapes"], last["reuse"])]
    }


def totals(rows, indices):
    result = {}
    for block in auriga.BLOCKS:
        runs, candidates = zip(*(rows[i][block] for i in indices), strict=True)
        result[block] = dict(
            queries=len(indices),
            searches=dict(Counter(runs)),
            placements=sum(candidates),
        )
    return result


def run(kit, base, out):
    with Training(kit) as t:
        (_, _, original, extra, last), source = capella.read(t, base)
        rows = [distinct(*record) for record in zip(original, extra, last, strict=True)]
        masks = sheet.masks(t)
        counts = {k: totals(rows, ids) for k, (ids, *_) in masks.items()}
        counts["all"] = totals(rows, range(len(rows)))
        book, stamp = daybreak.check(t, base, base / "auriga")
        meta = load(base / "auriga-dist/manifest.json")
        path = base / "auriga-dist/distance.npy"
        d = np.load(path, allow_pickle=False)
        require(
            book["models"] == auriga.counts()
            and meta["source"] == stamp
            and meta["values"] == sha(path)
            and d.shape == (len(last), len(book["names"]))
            and np.isfinite(d).all()
            and d.min() >= 0,
            "Wrong inference or distance counts",
        )
        distances = dict(zip(book["names"], d.T, strict=True))
        reused = np.array([bool(r["reuse"]) for r in last])
        detail = {}
        for head in auriga.BUDGET:
            old = distances[head]
            added = distances[head + ".orcd"]
            require(
                np.array_equal(old[reused], added[reused]),
                "Repeated block changed the outcome",
            )
            detail[head] = {}
            for block in auriga.BLOCKS[1:]:
                new = distances[head + "." + block]
                pair = verify.measure(masks, old <= 2, new <= 2, new <= 1)
                detail[head][block] = {
                    task: v["against_truss"] for task, v in pair.items()
                }
        write(
            out,
            dict(
                counts=counts,
                identical=int(reused.sum()),
                geometry_only=detail,
                inputs=source,
                source=sha(__file__),
                geometry=digest(meta),
            ),
        )
        print(counts["all"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
