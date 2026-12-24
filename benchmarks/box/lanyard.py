"""Lanyard. Fit a small vote on external proteins and cross-fit it by accession.

This is a training diagnostic. Candidate coordinates, labels and identifiers
come only from the external training project. The production decision needs
a fixed vector of coefficients and scores in the recorded order.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from .compare import standard
from .plan import random_key, split


def inputs(file, participants):
    with np.load(file) as data:
        base = dict(data)
    if (
        any(split(f) != "valid" for f in base["family"])
        or len(set(base["pair"])) != len(base["pair"])
        or len(base["pair"]) != len(base["family"])
    ):
        raise ValueError("Expected an external held-out training cohort")
    components = {"existing": base["wide"]}
    for path in participants:
        if path.name in components:
            raise ValueError("Duplicate model name")
        with np.load(path / "selection.npz") as data:
            if not np.array_equal(data["pair"], base["pair"]):
                raise ValueError("Selectors used different external cases")
            label, values = data["label"], data["scores"]
            if "count" in data:
                start = np.r_[0, data["count"].cumsum()[:-1]]
                indices = start[:, None] + np.arange(24)[None, :]
                label, values = label[indices], values[indices]
            if not np.allclose(label, base["y"]) or not np.isfinite(values).all():
                raise ValueError("Inconsistent external candidates")
            components[path.name] = values
    position = -np.log1p(np.arange(24))
    components["rank"] = np.broadcast_to(position, base["y"].shape)
    scores = np.stack([standard(values.astype(float)) for values in components.values()], axis=-1)
    return base, list(components), scores


def fit(x, y, family, *, penalty=0.018, objective="likelihood"):
    # A query may have multiple equally acceptable outcomes. Maximize their
    # joint probability mass. The soft tail keeps near misses informative.
    quality = 0.85 * (y <= 2.0) + 0.15 * np.exp(-0.5 * np.square(y / 2.0))
    logq = np.log(np.maximum(1.0e-8, quality))
    ideal = quality / np.maximum(1.0e-8, quality.sum(1, keepdims=True))
    counts = Counter(family)
    importance = np.array([max(1.0, counts[f] / 35.0) ** (-0.35) for f in family]) * quality.max(1)
    importance /= max(1.0e-10, importance.sum())
    target = np.full(x.shape[2], 1.0 / (x.shape[2] - 2))
    target[0] = 1.0
    target[-1] = 0.0

    def value(weights):
        z = x @ weights
        if objective == "likelihood":
            loss = logsumexp(z, axis=1) - logsumexp(z + logq, axis=1)
            residual = softmax(z, axis=1) - softmax(z + logq, axis=1)
        elif objective == "list":
            loss = logsumexp(z, axis=1) - (ideal * z).sum(1)
            residual = softmax(z, axis=1) - ideal
        else:
            raise ValueError("Unknown calibration objective")
        norm = weights - target
        derivative = ((residual[..., None] * x).sum(1) * importance[:, None]).sum(0)
        return importance @ loss + penalty * (norm @ norm), derivative + 2.0 * penalty * norm

    result = minimize(
        value, target, jac=True, method="L-BFGS-B", bounds=[(0.0, 8.0) for _ in target[:-1]] + [(-0.5, 1.0)]
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def calibrate(file, participants, folds=5, penalty=0.018):
    base, components, x = inputs(file, participants)
    y, family = base["adjusted"], base["family"]
    assignment = np.array([random_key("lanyard-1" + f) % folds for f in family])
    if len(set(assignment)) != folds:
        raise ValueError("Insufficient distinct validation accessions")
    methods = {"nine": base["chosen"], "wide": base["chosen_wide"], "equal": x[:, :, :-1].sum(-1).argmax(1)}
    methods["blend"] = (x[:, :, 0] + x[:, :, 1:-1].mean(-1)).argmax(1)
    for i, name in enumerate(components[1:-1], 1):
        methods["with_" + name] = (x[:, :, 0] + x[:, :, i]).argmax(1)
    model = {}
    for objective in ("likelihood", "list"):
        predicted = np.full(len(y), -1)
        params = []
        for k in range(folds):
            held = assignment == k
            coeff = fit(x[~held], y[~held], family[~held], penalty=penalty, objective=objective)
            params.append(coeff.tolist())
            predicted[held] = (x[held] @ coeff).argmax(1)
        methods[objective] = predicted
        model[objective] = dict(
            folds=params, final=fit(x, y, family, penalty=penalty, objective=objective).tolist()
        )
    old = y[np.arange(len(y)), base["chosen"]] <= 2.0
    results = {}
    for name, index in methods.items():
        success = y[np.arange(len(y)), index] <= 2.0
        results[name] = dict(
            total=int(success.sum()),
            cross=int(success[~base["redock"]].sum()),
            redock=int(success[base["redock"]].sum()),
            gains=int((success & ~old).sum()),
            losses=int((~success & old).sum()),
        )
    return dict(
        cases=len(y),
        families=len(set(family)),
        folds=folds,
        penalty=penalty,
        components=components,
        parameters=model,
        validation=results,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("participants", nargs="+", type=Path)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--penalty", type=float, default=0.018)
    opts = p.parse_args()
    print(json.dumps(calibrate(opts.base, opts.participants, opts.folds, opts.penalty), indent=2))
