"""Filament. Compare refined orientations with a sparse physical score."""

import numpy as np


def pick(x, terms, weights, limit):
    if (
        limit not in (5, 9)
        or "switch" not in weights
        or set(weights) - {"switch", *terms}
        or len(set(terms)) != len(terms)
        or not 1 <= len(x) <= 9
        or x.shape[1] != len(terms)
    ):
        raise ValueError("Wrong pose selection contract")
    features = x[:limit].astype(float)
    v = np.asarray([weights.get(k, 0.0) for k in terms], float)
    diff = (features - features[0]) @ v
    diff[1:] += weights["switch"]
    if not np.isfinite(diff).all() or not np.isfinite(weights["switch"]):
        raise ValueError("Nonfinite physical contrast")
    return int(diff.argmax())
