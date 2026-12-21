"""Combine two full-library rankings without moving failed entries."""

import numpy as np


def combine(a, b, sid, valid, method="geometric"):
    sid = np.asarray(sid)
    valid = np.asarray(valid)
    if (
        sid.ndim != 1
        or valid.shape != sid.shape
        or valid.dtype.kind != "b"
        or len(np.unique(sid)) != len(sid)
    ):
        raise ValueError("Expected unique IDs and aligned boolean flags")
    ids = np.arange(len(sid))
    loc = ids[valid]
    ranks = []
    for order in (a, b):
        order = np.asarray(order)
        if (
            order.dtype.kind not in "iu"
            or not np.array_equal(np.sort(order), ids)
            or not np.array_equal(order[~valid], ids[~valid])
        ):
            raise ValueError("Expected a permutation preserving invalid slots")
        ranks.append(np.argsort(order[valid]).astype(float) + 1)
    x, y = ranks
    if method == "geometric":
        key = x * y
    elif method == "reciprocal":
        offset = max(1, len(ids) * 0.001)
        key = -1 / (x + offset) - 1 / (y + offset)
    elif method == "arithmetic":
        key = x + y
    else:
        raise ValueError("Unknown combination")
    ids[loc] = loc[np.lexsort((sid[loc], key))]
    return ids
