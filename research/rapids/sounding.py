"""Compare the local shape of energy and contact basins on unseen training folds."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from docking.rapids import cairn, sounding
from research.tributary import flint, training
from research.tributary.kit import Training, digest, sha, write
from . import current

VARIANTS = (
    ("plain", 0.0),
    ("depth", 1.65),
    ("contacts", 1.25),
    ("contacts", 2.5),
    ("dispersion", 1.65),
    ("potential", 1.65),
    ("shrink", 1.25),
    ("shrink", 2.5),
)


def run(kit, root, out):
    out.mkdir(exist_ok=False)
    start = monotonic()
    with Training(kit) as t:
        ds = training.Dataset(t, root)
        targets, proof = current.registered(t, root)
        fixed = {i: cairn.reduce_pairs(row.x) for i, row in ds.cases.items()}
        results = {}
        ridges = [0.03, 0.1]
        for mode, width in VARIANTS:
            name = f"{mode}-{width:g}"
            features = {
                i: (sounding.basin(fixed[i], row.d, width, mode) if width else fixed[i])
                for i, row in ds.cases.items()
            }
            size = features[t.ids[0]].shape[1]
            if size + 306 >= 1000:
                raise ValueError("Over budget")

            def observations(i):
                return current.preference(ds.cases[i], features[i], targets[i])

            equations = current.fold_equations(t, observations, size)
            beta = {
                k: np.column_stack([flint.solve_score((g, b[:, 1]), r) for r in ridges])
                for k, (g, b) in equations.items()
            }
            metrics = current.assess(t, features.__getitem__, targets, beta)
            artifact = {str(k): b.tolist() for k, b in beta.items()}
            write(out / (name + ".json"), artifact)
            results[name] = dict(count=size, weights=digest(artifact), metrics=metrics)
            print(
                name,
                size,
                [
                    (
                        round(v["cross"]["2"]["group"], 4),
                        v["cross"]["2"]["hits"],
                        v["redock"]["2"]["hits"],
                    )
                    for v in metrics
                ],
                round(monotonic() - start),
                flush=True,
            )
            features.clear()
        write(
            out / "manifest.json",
            dict(
                **ds.provenance,
                targets=proof,
                trials=results,
                ridges=ridges,
                source=sha(__file__),
                features_code=sha(sounding.__file__),
                reduced=sha(cairn.__file__),
                equations=sha(current.__file__),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "root", "out"):
        p.add_argument(field, type=Path)
    run(**vars(p.parse_args()))
