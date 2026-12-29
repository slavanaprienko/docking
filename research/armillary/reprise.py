"""Reuse verified physical decisions for entire rows of identical poses.

The key is stricter than equality after SDF serialization. The case, inputs,
writer, evaluator and unrounded coordinate bytes all have to agree. If even
one new position is missing, Daybreak recomputes every pose in that case.
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from research.tributary.kit import Training, load, digest, sha, write
from . import daybreak, capsule


def identical(x, y):
    if x.shape[1:] != y.shape[1:] or x.dtype != y.dtype:
        return None
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite coordinates")
    keys = {v.tobytes(): i for i, v in enumerate(x)}
    ids = [keys.get(v.tobytes()) for v in y]
    return None if None in ids else ids


def common(a, b):
    return a.keys() == b.keys() and all(a[k] == b[k] for k in a if k != "predictions")


def run(kit, base, old, score, new, out):
    with Training(kit) as t:
        prev, first = daybreak.check(t, base, old)
        nxt, second = daybreak.check(t, base, new)
    manifest = load(score / "manifest.json")
    data = score / "progress.jsonl"
    if not (
        common(first, second)
        and manifest["source"] == first
        and manifest["results"] == sha(data)
    ):
        raise ValueError("Changed scoring protocol")
    with data.open() as fh:
        checked = sorted(map(json.loads, fh), key=lambda v: v["index"])
    daybreak.filecheck(manifest, prev["rows"], checked)
    out.mkdir(exist_ok=False)
    write(out / "setup.json", second)
    at = nxt["names"].index(nxt["baseline"])
    count = 0
    dest = out / "progress.jsonl"
    with dest.open("x") as fh:
        for i, (r, s, row) in enumerate(
            zip(prev["rows"], nxt["rows"], checked, strict=True)
        ):
            if r["fold"] != s["fold"] or r["index"] != i or s["index"] != i:
                raise ValueError("Different cases")
            a = capsule.get(old, r)["xyz"]
            b = capsule.get(new, s)["xyz"]
            ids = identical(a, b)
            if ids is None:
                continue
            answers = [row["answers"][j] for j in ids]
            if len(answers) != s["positions"] or answers[at][1] != -1:
                raise ValueError("Missing original")
            fh.write(
                json.dumps(
                    dict(index=i, source=s["sha256"], answers=answers, physical=0),
                    allow_nan=False,
                )
                + "\n"
            )
            count += 1
    write(
        out / "manifest.json",
        dict(
            source=second,
            records=count,
            origin=digest(manifest),
            code=sha(__file__),
            results=sha(dest),
            physical=0,
        ),
    )
    print(count, len(checked), "cases with complete matches")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "old", "score", "new", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
