"""Compare linear contact scores across purged training folds.

A case contributes sufficient statistics only to the rounds in which it is
allowed for fitting. Grouping identical membership sets avoids constructing a
common covariance that includes check or purge cases.
"""

from collections import defaultdict
from pathlib import Path
import argparse
import time

import numpy as np

from docking.rapids import brim
from research.tributary import flint, training
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.labels import summary
from research.tributary.sample import read_jobs


def registered(t, root):
    target = root.with_name(
        "channel" if root.name == "first" else root.name + "-channel"
    )
    src, rows = training.checked_table(
        target, t, load(root / "manifest.json"), read_jobs(root)
    )
    if src["key"] != "xyz" or src["source"] != sha(
        Path(__file__).with_name("channel.py")
    ):
        raise ValueError("Different coordinate or distance calculation")
    return {row["id"]: np.asarray(row["rmsd"]) for row in rows}, digest(src)


def partition(t, final=False):
    if final:
        return {i: (0,) for i in t.ids}
    membership = defaultdict(list)
    for k, (fit, check) in enumerate(t.folds, 1):
        if set(fit) & set(check):
            raise ValueError("Fold collision")
        for i in fit:
            membership[i].append(k)
    return {i: tuple(membership[i]) for i in t.ids}


def fold_equations(t, data, p, final=False):
    """data(i) returns a case design, targets, weights and a normalization scalar."""
    masks = defaultdict(list)
    for key, folds in partition(t, final).items():
        if folds:
            masks[folds].append(key)
    result = {f: [np.zeros((p, p)), None, 0.0] for f in ([0] if final else range(1, 6))}
    for mask, keys in sorted(masks.items()):
        for a in range(0, len(keys), 128):
            examples = [data(i) for i in keys[a : a + 128]]
            x, y, w, unit = zip(*examples, strict=True)
            scale = np.sqrt(np.concatenate(w)).astype(np.float32)[:, None]
            design = np.concatenate(x).astype(np.float32, copy=False) * scale
            target = np.concatenate(y).astype(np.float32, copy=False) * scale
            g = (design.T @ design).astype(np.float64)
            rhs = (design.T @ target).astype(np.float64)
            for k in mask:
                result[k][0] += g
                if result[k][1] is None:
                    result[k][1] = np.zeros_like(rhs)
                result[k][1] += rhs
                result[k][2] += sum(unit)
    if any(r[2] <= 0 for r in result.values()):
        raise ValueError("Empty fitting side")
    return {k: (g / scale, b / scale) for k, (g, b, scale) in result.items()}


def preference(case, features, r, power=0.5, focus="uniform", ys=None):
    y = case.y
    good = training.target(y)
    scale = case.weight**power
    w = np.ones(len(good))
    if focus == "front":
        # Emphasize the top of a label-independent energy ordering.
        w += 6.0 * np.exp(-np.arange(len(good)) / 10.0)
    elif focus == "hard":
        w += 2.0 * good + 4.0 * np.exp(-np.arange(len(good)) / 12.0)
    elif focus != "uniform":
        raise ValueError(focus)
    w /= w.sum()
    if ys is None:
        smooth = np.exp(-0.5 * (r / 1.55) ** 2)
        ys = np.stack(
            [good, training.target(r), smooth, 1.0 / (1.0 + (r / 2.3) ** 3)], axis=1
        )
    centered = ys - w @ ys
    target = centered / np.sqrt(np.maximum(0.075**2, w @ (centered**2)))
    quality = min(1.0, np.exp(0.43 * (2.5 - y.min()))) ** 2
    xx = (
        features - np.mean(features, axis=0)
        if focus == "uniform"
        else features - w.astype("f") @ features
    )
    return xx, target, w * scale * quality, scale


def assess(t, design, dist, coef):
    selected = {}
    for k, (_, check) in enumerate(t.folds, 1):
        for i in check:
            if i in selected:
                raise ValueError("Duplicate fold assignment")
            selected[i] = np.argmax(design(i) @ coef[k], axis=0)
    if set(selected) != set(t.ids):
        raise ValueError("Missing predictions")
    scores = np.array([dist[i][selected[i]] for i in t.ids])
    return [summary(t, t.ids, r) for r in scores.T]


def configs(fast=False):
    for m in ["raw", "mix", "z", "limit", "rarity"]:
        yield m, False, 0.5, "uniform"
    if fast:
        return
    for m in ["raw", "mix"]:
        yield m, True, 0.5, "uniform"
        yield m, False, 0.5, "front"
        yield m, False, 0.5, "hard"
        for p in (0.0, 1.0):
            yield m, False, p, "uniform"


def train(kit, root, out, fast=False):
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    with Training(kit) as t:
        ds = training.Dataset(t, root)
        r, proof = registered(t, root)
        record = {}
        for a, context, power, focus in configs(fast):
            tag = f"{a}-{int(context)}-{power:g}-{focus}"

            def design(i):
                case = ds.cases[i]
                return brim.measure(case.x, case.d, a, context)

            def sample(i):
                return preference(ds.cases[i], design(i), r[i], power, focus)

            width = design(t.ids[0]).shape[1]
            eq = fold_equations(t, sample, width)
            ridges = (0.01, 0.03, 0.10)
            b = {
                k: np.concatenate(
                    [flint.solve_score(g, ridge) for ridge in ridges], axis=1
                )
                for k, g in eq.items()
            }
            values = assess(t, design, r, b)
            for j, v in enumerate(values):
                name = (
                    f"{tag}-{ridges[j // 4]}-"
                    + ["mixed", "registered", "smooth", "broad"][j % 4]
                )
                record[name] = dict(metrics=v, count=width)
            print(
                tag,
                width,
                [round(x["cross"]["2"]["group"] * 100, 2) for x in values],
                f"{time.monotonic() - start:.1f}s",
                flush=True,
            )
            write(
                out / (tag + ".json"),
                dict(
                    scores=values, weights=digest({k: z.tolist() for k, z in b.items()})
                ),
            )
        write(
            out / "manifest.json",
            dict(
                **ds.provenance,
                targets=proof,
                source=sha(__file__),
                transforms=sha(brim.__file__),
                trials=record,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("kit", "root", "out"):
        p.add_argument(x, type=Path)
    p.add_argument("--fast", action="store_true")
    train(**vars(p.parse_args()))
