"""Evaluate frozen, portable voting models on a larger external validation cohort.

Only the validation groups from the training roster are used here. Recompute
each vote from saved coordinate and interaction data and check that the original
validation prefix is unchanged before using the longer sequence in calibration.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np

from docking.refine import box, sounder, sounder_tree
from .learn import roster


def predict(row, *, root, models):
    with np.load(root / "decoys" / "valid" / (row["pair"] + ".npz")) as z:
        if (
            str(z["schema"]) != sounder.schema()
            or row["pair"] != str(z["pair"])
            or row["family"] != str(z["family"])
        ):
            raise ValueError("Unknown external candidate set")
        x, y = z["features"][:24], z["label"][:24]
        atom, edge, xyz = z["atom"][:24], z["edges"], z["xyz"][:24]
    results = []
    for file, digest in models:
        if file.name == "portable.npz":
            vote = sounder_tree.load(str(file), digest).predict(x)
        else:
            vote = box.network(str(file), digest).predict(atom, edge, x, xyz)
        if vote.shape != (24,) or not np.isfinite(vote).all():
            raise ValueError("Invalid portable predictions")
        results.append(vote)
    return y, np.stack(results)


def check(path, pairs, y, score):
    with np.load(path) as z:
        old = z["pair"]
        if not np.array_equal(pairs[: len(old)], old):
            raise ValueError("The candidate list is not a prefix of this validation cohort")
        labels, scores = z["label"], z["scores"]
        if "count" in z:
            pos = np.r_[0, z["count"].cumsum()[:-1]][:, None] + np.arange(24)
            labels, scores = labels[pos], scores[pos]
        np.testing.assert_array_equal(labels, y[: len(old)])
        np.testing.assert_allclose(scores, score[: len(old)], rtol=1.0e-5, atol=2.0e-5)
        return len(old)


def run(args):
    groups, _ = roster(args.root, args.upto)
    valid = groups["valid"]
    if len({x.name for x in args.models}) != len(args.models):
        raise ValueError("Use unique model names")
    args.dest.mkdir(parents=True, exist_ok=False)
    models = []
    for parent in args.models:
        name = "portable.npz" if (parent / "portable.npz").exists() else "best.npz"
        path = parent / name
        models.append((path, sha256(path.read_bytes()).hexdigest()))
    start = monotonic()
    data = []
    with ProcessPoolExecutor(args.workers) as pool:
        job = partial(predict, root=args.root, models=models)
        for i, item in enumerate(pool.map(job, valid, chunksize=4), 1):
            data.append(item)
            if i == 8 or i % 500 == 0 or i == len(valid):
                print(i, round(monotonic() - start, 1), flush=True)
    y, pred = map(np.stack, zip(*data, strict=True))
    pair = np.array([r["pair"] for r in valid])
    for j, (parent, (_, digest)) in enumerate(zip(args.models, models, strict=True)):
        scores = pred[:, j]
        replay = check(parent / "selection.npz", pair, y, scores)
        summary = dict(
            model=parent.name,
            sha256=digest,
            matched=replay,
            total=len(valid),
            near=int((y[np.arange(len(y)), scores.argmax(1)] <= 2.0).sum()),
        )
        print(summary, flush=True)
        out = args.dest / parent.name
        out.mkdir()
        np.savez_compressed(out / "selection.npz", label=y, pair=pair, scores=scores)
        (out / "study.json").write_text(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--upto", type=int)
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args())
