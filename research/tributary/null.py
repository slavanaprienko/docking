"""Within-case label permutation control for Flint on purged training folds.

Preserve the search order, case weights and distribution of distances in
every pool. Destroy only the match between a pose and its target accuracy.
"""

import argparse
from pathlib import Path

import numpy as np

from . import flint
from .kit import Training, digest, sha, write
from .training import Dataset, aggregate, display, record, case_weights, target


def permutations(fit, fold, repeats):
    size = fit[0].x.shape[1]
    g = np.zeros((size, size))
    b = np.zeros((size, repeats + 1))
    generator = np.random.default_rng([17, fold])
    w = case_weights(fit, 0.5)
    for lo in range(0, len(fit), 256):
        cases = fit[lo : lo + 256]
        n = sum(len(c.y) for c in cases)
        a = np.empty((n, size), np.float32)
        y = np.empty((n, repeats + 1), np.float32)
        i = 0
        for j, c in enumerate(cases):
            quality = target(c.y)
            quality -= quality.mean()
            scale = np.sqrt(w[lo + j] / len(c.y)) * min(
                1.0, np.exp(0.43 * (2.5 - c.y.min()))
            )
            quality = quality * scale / max(quality.std(), 0.075)
            stop = i + len(quality)
            a[i:stop] = (c.x - c.x.mean(axis=0)) * scale
            y[i:stop, 0] = quality
            for k in range(repeats):
                y[i:stop, k + 1] = generator.permutation(quality)
            i = stop
        g += a.T @ a
        b += a.T @ y
    active = flint.design("nores")
    return np.stack(
        [
            flint.solve_score((g / len(fit), rhs / len(fit)), 0.03, active)
            for rhs in b.T
        ],
        axis=1,
    )


def main(kit, samples, output):
    repeats = 10
    with Training(kit) as t:
        ds = Dataset(t, samples)
        output.mkdir(parents=True, exist_ok=False)
        predictions = {}
        for fold in range(1, 6):
            fit, check = ds.split(fold)
            beta = permutations(fit, fold, repeats)
            for c in check:
                z = c.x @ beta
                record(
                    predictions,
                    c,
                    [
                        ("real" if k == 0 else f"shuffle_{k}", v)
                        for k, v in enumerate(z.T)
                    ],
                )
            print("Completed fold", fold, flush=True)
        r = aggregate(ds, predictions)
        expected = {}
        for task in ("cross", "redock"):
            groups = {}
            for c in ds.cases.values():
                if c.task == task:
                    groups.setdefault(c.group, []).append(float(np.mean(c.y <= 2.0)))
            expected[task] = float(np.mean([np.mean(v) for v in groups.values()]))
        display(r)
        print("Expected group average if uniform", expected)
        write(
            output / "manifest.json",
            dict(
                **ds.provenance,
                metrics=r,
                uniform=expected,
                source=sha(__file__),
                seed=17,
                repeats=repeats,
                selection=digest(predictions),
            ),
        )
        write(output / "selection.json", predictions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "output"):
        p.add_argument(field, type=Path)
    main(**vars(p.parse_args()))
