"""Fit a small extra linear score on independently proposed, refined orientations."""

from collections import Counter
import argparse
from pathlib import Path
import numpy as np

from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import read_jobs, read_case, numeric_save
from research.tributary.training import checked_table
from research.rapids import channel
from . import jasper, nested, options, pools, lode

# Each alternative is a separate experiment. Only one selector is needed at inference.
TRIALS = {
    "support": (("vote",), 0.03),
    "parts": (("vote", "parts"), 0.03),
    "movement": (("vote", "parts", "move"), 0.03),
    "after": (("vote", "parts", "move", "after"), 0.03),
    "jasper": (("vote", "parts", "move", "after", "change"), 0.03),
    "shrink": (("vote", "parts", "move", "after", "change"), 0.15),
}


def validate_subsets(t, sample, meta, root):
    if (
        meta["data"] != t.provenance()
        or meta["method"] != sha(jasper.__file__)
        or meta["source"] != sha(options.__file__)
        or meta["jobs_sha256"] != digest(sample)
        or len(meta["names"]) != len(set(meta["names"]))
        or 679 + len(meta["names"]) >= 1000
    ):
        raise ValueError("Invalid modes")
    requests, lineage = pools.roster(t, root)
    _, stamp = nested.verified(t, lineage, root / "intersections.json")
    if (
        stamp != meta["nested"]
        or any(meta[k] != v for k, v in lineage.items())
        or [(r.key, r.fold) for r in requests] != [(r["id"], r["fold"]) for r in sample]
    ):
        raise ValueError("Different held-out inputs")
    members = options.blocks(t)
    if digest(members) != meta["membership"]:
        raise ValueError("Wrong inner fold split")
    return members


def slices(row, data, membership, names):
    ids = data["outer"]
    x = data["x"]
    labs = np.asarray(row["rmsd"], dtype=float)
    if (
        len(ids) != len(x)
        or len(x) != len(labs)
        or len(x) != len(data["xyz"])
        or x.shape[1] != len(names)
        or not np.all(np.isfinite(x))
        or not np.isfinite(labs).all()
    ):
        raise ValueError("Missing refined data")
    expected = {row["fold"], *membership}
    lengths = Counter(ids.tolist())
    if (
        set(lengths) != expected
        or row["fold"] in membership
        or max(lengths.values()) > 9
        or not np.isfinite(data["xyz"]).all()
    ):
        raise ValueError("Disallowed inner fit")
    return {f: np.flatnonzero(ids == f) for f in expected}


def dataset(t, root, folder):
    meta = load(folder / "manifest.json")
    rows = read_jobs(folder)
    members = validate_subsets(t, rows, meta, root)
    labels, values = checked_table(folder / "channel", t, meta, rows)
    if labels["source"] != sha(channel.__file__) or labels["key"] != "xyz":
        raise ValueError("Wrong geometric endpoint")
    blocks = {f: {} for f in range(1, 6)}
    held = {}
    names = meta["names"]
    for r, v in zip(rows, values, strict=True):
        key = r["id"]
        data = read_case(folder, r)
        sel = slices(dict(**v, fold=r["fold"]), data, members[key], names)
        # Store labels only alongside inner representations. The evaluator reads
        # the outer data after the selector is fitted and the decisions are fixed.
        for f, ids in sel.items():
            if f == r["fold"]:
                held[key] = (f, data["x"][ids], data["xyz"][ids])
            else:
                blocks[f][key] = (data["x"][ids], np.asarray(v["rmsd"])[ids])
    return (
        names,
        blocks,
        held,
        dict(input=digest(meta), labels=digest(labels), data=t.provenance()),
    )


def fit(t, blocks, names, trials):
    scores = {}
    guard = names.index("move.gap")
    for fold, (allowed, check) in enumerate(t.folds, 1):
        rows = blocks[fold]
        if set(rows) != set(allowed) or set(rows).intersection(check):
            raise ValueError("Selector can use only the outer fitting set")
        w = [t.data.rows[k]["weight"] for k in allowed]
        y = [
            np.where(
                rows[k][0][:, guard] >= 0.75, rows[k][1], np.maximum(3.0, rows[k][1])
            )
            for k in allowed
        ]
        fits = {}
        for m, (groups, ridge) in trials.items():
            cols = [j for j, n in enumerate(names) if n.partition(".")[0] in groups]
            x = [rows[i][0][:, cols] for i in allowed]
            objective = lode.Likelihood.build(x, y, w, ridge)
            beta, stats = objective.fit(None, 0.0)
            fits[m] = dict(
                coefficients=dict(
                    zip([names[k] for k in cols], beta.tolist(), strict=True)
                ),
                penalty=ridge,
                statistics=stats,
            )
        scores[fold] = dict(models=fits, fit=digest(allowed), check=digest(check))
        print("Finished outer fold", fold, len(allowed), flush=True)
    return scores


def choice(x, names, model):
    weights = model["coefficients"]
    if not set(weights) <= set(names) or len(weights) + 679 >= 1000:
        raise ValueError("Unknown term or coefficient budget exceeded")
    score = x @ np.asarray([weights.get(k, 0.0) for k in names])
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite decision")
    return int(score.argmax())


def save(t, names, held, models, meta, out, trials):
    rows = []
    for k in t.ids:
        f, x, coords = held[k]
        fits = models[f]["models"]
        selected = [0] + [choice(x, names, fits[m]) for m in trials]
        poses = coords[selected]
        sha256 = numeric_save(out / (k + ".npz"), xyz=poses)
        flags = (x[selected, names.index("move.gap")] >= 0.75).tolist()
        rows.append(
            dict(
                id=k,
                fold=f,
                sha256=sha256,
                steric=flags,
                poses=len(poses),
                choices=selected,
            )
        )
    import json

    with (out / "jobs.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    write(out / "models.json", models)
    write(
        out / "manifest.json",
        dict(
            **meta,
            names=["jade", *trials],
            source=sha(__file__),
            jobs_sha256=digest(rows),
            models=digest(models),
            counts={
                n: len(m["coefficients"]) + 679 for n, m in models[1]["models"].items()
            },
        ),
    )


def run(kit, root, folder, out):
    with Training(kit) as t:
        out.mkdir(exist_ok=False)
        names, blocks, held, meta = dataset(t, root, folder)
        scores = fit(t, blocks, names, TRIALS)
        save(t, names, held, scores, meta, out, TRIALS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "root", "folder", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
