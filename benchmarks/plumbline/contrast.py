"""Compare validation choices on the same external examples, resampling accessions."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np


def load(path, name):
    records = {}
    for source, scores in json.loads(path.read_bytes())["rows"]:
        pair = source["pair"]
        if pair in records or source["split"] != "valid":
            raise ValueError("Repeated or non-validation complex")
        if scores is not None and (not np.isfinite(scores[name]) or scores[name] < 0.0):
            raise ValueError("Invalid RMSD")
        records[pair] = source, bool(scores and scores[name] <= 2.0)
    return records


def compare(left, right, *, exclude=(), repeats=10000, seed=17):
    if left.keys() != right.keys() or any(left[k][0] != right[k][0] for k in left):
        raise ValueError("The validation panels must match")
    keys = sorted(set(left).difference(exclude))
    if not keys:
        raise ValueError("No paired validation examples")
    families, group = np.unique([left[k][0]["family"] for k in keys], return_inverse=True)
    n = len(families)
    before = np.array([left[k][1] for k in keys], dtype=int)
    after = np.array([right[k][1] for k in keys], dtype=int)
    delta = after - before
    size = np.bincount(group)
    changes = np.bincount(group, weights=delta)
    family = changes / size
    samples = np.random.default_rng(seed).integers(n, size=(repeats, n))
    sampled = 100.0 * changes[samples].sum(1) / size[samples].sum(1)
    balanced = 100.0 * family[samples].mean(1)
    return dict(
        n=len(keys),
        groups=n,
        before=int(before.sum()),
        after=int(after.sum()),
        gain=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        groups_improved=int((changes > 0).sum()),
        groups_worse=int((changes < 0).sum()),
        largest_effect=int(changes.max()),
        smallest_effect=int(changes.min()),
        pp=round(float(delta.mean() * 100), 3),
        mean_group_pp=round(float(family.mean() * 100), 3),
        ci=np.quantile(sampled, [0.025, 0.975]).round(3).tolist(),
        group_ci=np.quantile(balanced, [0.025, 0.975]).round(3).tolist(),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("old")
    p.add_argument("after", type=Path)
    p.add_argument("new", nargs="+")
    p.add_argument("--skip-prefix", type=int, default=0)
    args = p.parse_args()
    left = load(args.before, args.old)
    exclude = ()
    if args.skip_prefix:
        from .generate import roster

        exclude = [r["pair"] for r in roster()[: args.skip_prefix]]
    for name in args.new:
        print(name, json.dumps(compare(left, load(args.after, name), exclude=exclude)))
