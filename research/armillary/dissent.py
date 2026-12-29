"""Account for the disagreements between two frozen first poses, by protein group."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from research.keystone import sheet
from research.tributary.kit import Training, load, write, sha, digest
from . import daybreak, sundial, verify
from .samples import STUDY, require


def verdicts(t, base, tag, name, control):
    book, stamp = daybreak.check(t, base, base / ("hairspring-" + tag))
    meta = load(base / (tag + "-checks") / "manifest.json")
    path = base / (tag + "-checks") / "progress.jsonl"
    evaluation = load(base / "analysis" / ("hairspring-" + tag + ".json"))
    require(
        meta["source"] == stamp
        and meta["results"] == sha(path)
        and digest(meta) == evaluation["source"]
        and book["baseline"] == "truss",
        "Unverified poses",
    )
    j = book["names"].index(name)
    with path.open() as f:
        rows = sorted(map(json.loads, f), key=lambda r: r["index"])
    daybreak.filecheck(meta, book["rows"], rows)
    hit = []
    for r, c in zip(rows, control, strict=True):
        score = c["evaluations"]["truss"]
        d, fail = r["answers"][j]
        if fail == -1:
            require(
                abs(d - score["rmsd"]) <= 0.001 and (d <= 2) == score["geometry"],
                "Different control",
            )
            hit.append(score["hit"])
        else:
            hit.append(sundial.decode([[d, fail]])[1][0])
    return np.array(hit, bool), evaluation["results"][name]


def groups(g, a, b):
    require(
        len(g) == len(a) == len(b) and a.dtype == b.dtype == bool,
        "Unmatched alternatives",
    )
    views = np.stack(
        [
            np.bincount(g, weights=mask).astype(int)
            for mask in (~a & ~b, a & ~b, ~a & b, a & b)
        ],
        axis=1,
    )
    n = views.sum(1)
    require(np.all(n > 0) and n.sum() == len(g), "Absent group")
    return dict(
        columns=["neither", "first_only", "second_only", "both"],
        totals=views.sum(0).tolist(),
        by_group=views.tolist(),
        any_count=int((a | b).sum()),
        any_mean=float(np.mean(1.0 - views[:, 0] / n)),
    )


def run(kit, base, train, out):
    methods = [("halley", "agree.wider"), ("cassini", "flow.alt")]
    with Training(kit) as t:
        score = load(STUDY / "decision.json")["scores"]["truss"]["score"]
        old, _ = verify.checked(t, train / "truss-pb", None, expected=score)
        pair = [verdicts(t, base, *key, old) for key in methods]
        result = {}
        for task, (ix, g, _) in sheet.masks(t).items():
            for hit, row in pair:
                require(
                    int(hit[ix].sum()) == row[task]["hits"]
                    and np.array_equal(
                        np.bincount(g, weights=hit[ix]),
                        np.array(row[task]["paired"])[:, 0],
                    ),
                    "Different check counts",
                )
            result[task] = groups(g, *(r[ix] for r, _ in pair))
    write(
        out,
        dict(
            first=methods[0],
            second=methods[1],
            diagnostic=True,
            description="Upper bound with hindsight on the five purged training folds.",
            **result,
        ),
    )
    print(
        result["cross"]["totals"],
        result["cross"]["any_count"],
        result["cross"]["any_mean"],
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for key in ("kit", "base", "train", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
