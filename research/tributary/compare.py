"""Five-fold pose selection. Save only predictions from models that excluded that check fold."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from docking.tributary import observables
from . import flint
from .kit import Training, digest, sha, write
from .training import Dataset, aggregate, display, record, vote_options


def compare_linear(data, output):
    predictions = {}
    for i in range(1, 6):
        start = monotonic()
        fit, check = data.split(i)
        models = dict(flint.experiment(fit))
        write(
            output / f"fold{i}.json",
            dict(
                fit_ids=digest([c.key for c in fit]),
                check_ids=digest([c.key for c in check]),
                coefs={k: v.tolist() for k, v in models.items()},
            ),
        )
        weights = np.array(list(models.values()), np.float32).T.copy()
        for c in check:
            record(predictions, c, [("rill", -c.x[:, 0])])
            scores = c.x @ weights
            for j, name in enumerate(models):
                methods = [
                    (name + "_" + v, s)
                    for v, s in vote_options(scores[:, j], c.d, [0, 0.5, 1.5])
                ]
                record(predictions, c, methods)
        print(
            f"fold {i} fit {len(fit)} check {len(check)} in {monotonic() - start:.1f}s",
            flush=True,
        )
    return predictions


def main(kit, samples, output):
    with Training(kit) as data:
        ds = Dataset(data, samples)
        output.mkdir(parents=True, exist_ok=False)
        predictions = compare_linear(ds, output)
        metrics = aggregate(ds, predictions)
        display(metrics)
        write(output / "selection.json", predictions)
        write(output / "metrics.json", metrics)
        write(
            output / "manifest.json",
            dict(
                **ds.provenance,
                source=sha(__file__),
                flint=sha(flint.__file__),
                observables=sha(observables.__file__),
                metrics=digest(metrics),
                selection=digest(predictions),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "output"):
        p.add_argument(field, type=Path)
    main(**vars(p.parse_args()))
