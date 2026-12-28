"""Train a query-grouped pairwise tree ranker and export ordinary numeric arrays."""

import argparse
import gc
from pathlib import Path
from time import monotonic

import numpy as np

from docking.tributary import observables
from docking.tributary.forest import blend, Forest
from . import flint
from .kit import Training, digest, load, sha, write
from .training import Dataset, aggregate, case_weights, display, record


def export(model, n):
    result = {k: [] for k in ("roots", "feature", "value", "left", "right")}

    def node(t):
        j = len(result["value"])
        if "leaf_value" in t:
            result["feature"].append(-1)
            result["value"].append(t["leaf_value"])
            result["left"].append(j)
            result["right"].append(j)
        else:
            if t["decision_type"] != "<=" or t["missing_type"] == "Zero":
                raise ValueError("Canopy expects ordinary numerical splits")
            result["feature"].append(t["split_feature"])
            result["value"].append(t["threshold"])
            result["left"].append(0)
            result["right"].append(0)
            result["left"][j] = node(t["left_child"])
            result["right"][j] = node(t["right_child"])
        return j

    for tree in model.dump_model(num_iteration=n)["tree_info"]:
        result["roots"].append(node(tree["tree_structure"]))
    return result


def rows_for_fit(c, limit):
    # Always keep low-energy competitors and a sample across the tail. Include
    # near-native hard positives regardless of their initial rank (fit only).
    if limit >= len(c.y):
        return np.arange(len(c.y))
    return np.union1d(
        np.union1d(
            np.arange(limit // 2),
            np.linspace(limit // 2, len(c.y) - 1, limit // 2, dtype=int),
        ),
        np.flatnonzero(c.y <= 2.5),
    )


def design(c):
    return observables.tree_features(c.x, c.d)


def train(cases, *, iterations, workers, seed=17, limit=40, power=0.5):
    import lightgbm as lgb

    params = dict(
        objective="lambdarank",
        metric="None",
        num_threads=workers,
        seed=seed,
        learning_rate=0.07,
        deterministic=True,
        force_col_wise=True,
        num_leaves=15,
        min_data_in_leaf=96,
        max_bin=47,
        feature_fraction=0.32,
        lambda_l2=5.0,
        lambdarank_truncation_level=8,
        label_gain=[0, 1, 3, 9, 15],
        verbosity=-1,
    )
    chosen = [rows_for_fit(c, limit) for c in cases]
    sizes = [len(r) for r in chosen]
    x = np.empty((sum(sizes), design(cases[0]).shape[1]), np.float32)
    y = np.empty(len(x), np.int32)
    weights = np.repeat(case_weights(cases, power), sizes)
    start = 0
    for c, ids in zip(cases, chosen):
        end = start + len(ids)
        x[start:end] = design(c)[ids]
        y[start:end] = np.searchsorted(
            [-4.0, -3.0, -2.0, -1.0], -c.y[ids], side="right"
        )
        start = end
    dataset = lgb.Dataset(x, label=y, weight=weights, group=sizes, params=params)
    model = lgb.train(params, dataset, num_boost_round=iterations)
    return model


def run_fold(data, number, workers, output, steps=(48, 128, 256)):
    fit, check = data.split(number)
    settings = dict(power=0.5, ridge=0.03, subset="nores")
    physics = flint.train(fit, settings)
    model = train(fit, iterations=max(steps), workers=workers)
    predictions = {}
    for count in steps:
        art = export(model, count)
        x0 = design(check[0])
        trees = Forest(art, x0.shape[1])
        # Check the compact inference representation using the exact same
        # observations as the training library, before any score combination.
        expected = model.predict(
            x0, num_iteration=count, num_threads=workers, raw_score=True
        )
        np.testing.assert_allclose(
            trees.predict(x0), expected, rtol=1.0e-11, atol=1.0e-11
        )
        # Score full held-out pools at once, without the subsampling used for fitting.
        x = np.concatenate([design(c) for c in check])
        raw = model.predict(x, num_iteration=count, num_threads=workers, raw_score=True)
        del x
        start = 0
        for c in check:
            v = c.x @ physics
            s = raw[start : start + len(c.y)]
            record(
                predictions,
                c,
                [
                    (f"canopy_{count}_{ratio:g}", blend(v, s, ratio))
                    for ratio in (0.25, 0.5, 0.75, 1.0)
                ],
            )
            start += len(c.y)
    write(
        output / f"fold{number}.json",
        dict(
            fit_ids=digest([c.key for c in fit]),
            check_ids=digest([c.key for c in check]),
            settings=settings,
            linear=physics.tolist(),
            forest=art,
            trees=model.num_trees(),
            params=model.params,
            predictions=predictions,
        ),
    )


def main(kit, samples, output, workers, fold):
    with Training(kit) as training:
        data = Dataset(training, samples)
        if fold:
            output.mkdir(parents=True, exist_ok=True)
            folds = [fold]
        else:
            output.mkdir(parents=True, exist_ok=False)
            folds = range(1, 6)
        for i in folds:
            t = monotonic()
            run_fold(data, i, workers, output)
            gc.collect()
            print(f"Fold {i} finished in {monotonic() - t:.1f}s", flush=True)
        if fold:
            return
        predictions = {}
        for i in folds:
            r = load(output / f"fold{i}.json")
            for method, rows in r["predictions"].items():
                if set(rows) != set(training.folds[i - 1][1]):
                    raise ValueError("Wrong check roster")
                predictions.setdefault(method, {}).update(rows)
        metrics = aggregate(data, predictions)
        display(metrics)
        write(output / "selection.json", predictions)
        write(output / "metrics.json", metrics)
        write(
            output / "manifest.json",
            dict(
                **data.provenance,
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
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--fold", type=int, choices=range(1, 6))
    main(**vars(p.parse_args()))
