"""Refit the selected designs on every eligible Headwaters training row.

There is no data role option. The trainer accepts exactly the pinned training
kit plus its own verified, full Rill cache. No model or calibration is loaded.
"""

import argparse
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np

from docking.tributary import observables
from docking.tributary.forest import Forest
from . import canopy, eddy, flint
from .kit import Training, digest, sha, write
from .package import make_package
from .training import Dataset
from .sample import machine


def sources(root):
    root = Path(root)
    files = [
        f
        for package in ("research/tributary", "docking/tributary")
        for f in (root / package).rglob("*")
        if f.suffix in {".py", ".cpp", ".hpp"} and "facet" not in f.parts
    ]
    return {str(f.relative_to(root)): sha(f) for f in sorted(files)}


def main(kit, samples, output, workers):
    start = monotonic()
    recipe = dict(
        flint=dict(power=0.5, ridge=0.03, subset="nores"),
        canopy=dict(iterations=256, limit=40, power=0.5, seed=17, workers=workers),
        fraction=0.5,
        eddy=dict(ridge=0.02, scale=1.0),
    )
    with Training(kit) as training:
        training.data.verify()
        data = Dataset(training, samples)
        cases = list(data.cases.values())
        if [c.key for c in cases] != training.ids:
            raise ValueError("Need the entire training roster")
        output.mkdir(parents=True, exist_ok=False)
        print(
            f"Verified {len(cases)} cases and {data.provenance['poses']} poses",
            flush=True,
        )
        weights = flint.train(cases, recipe["flint"])
        print(f"Linear fit completed at {monotonic() - start:.1f}s", flush=True)
        tree = canopy.train(cases, **recipe["canopy"])
        art = canopy.export(tree, recipe["canopy"]["iterations"])
        # Prediction parity on a deterministic slice of the fitting cases.
        # The final wrapper loads only numeric nodes, without LightGBM.
        x = np.concatenate([canopy.design(c) for c in cases[::79]])
        expected = tree.predict(x, num_threads=workers, raw_score=True)
        forest = Forest(art, x.shape[1])
        received = np.concatenate(
            [forest.predict(x[j : j + 96]) for j in range(0, len(x), 96)]
        )
        np.testing.assert_allclose(expected, received, rtol=1.0e-10, atol=1.0e-10)
        tree_record = dict(
            trees=len(art["roots"]),
            nodes=len(art["value"]),
            verification_rows=len(x),
            max_error=float(np.max(np.abs(expected - received))),
        )
        print(
            f"Tree fit completed at {monotonic() - start:.1f}s", tree_record, flush=True
        )
        eq = eddy.normal_equations(kit, training, samples, workers, final=True)[0]
        forces = eddy.fit(eq, recipe["eddy"]["ridge"])
        protocol = dict(
            role="train",
            suite=training.suite,
            fit_ids=digest(training.ids),
            files=training.files,
            accepted=len(cases),
            displacement_cases=eq[2],
        )
        model = make_package(
            output / "models",
            data.provenance["settings"],
            protocol,
            weights,
            art,
            forces,
            fraction=recipe["fraction"],
            scale=recipe["eddy"]["scale"],
        )
        record = dict(
            training=data.provenance,
            role="train",
            candidate=model,
            recipe=recipe,
            code=sources(Path(__file__).resolve().parents[2]),
            environment=machine(),
            versions={
                p: version(p)
                for p in ("rdkit", "numpy", "scipy", "lightgbm", "pybind11")
            },
            rank_coefficients=len(flint.design("nores")),
            motion_coefficients=len(forces),
            displacement_cases=eq[2],
            tree=tree_record,
            feature_names=digest(observables.names()),
        )
        write(output / "training.json", record)
        print(f"{model} finished in {monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("kit", "samples", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--workers", type=int, default=4)
    main(**vars(p.parse_args()))
