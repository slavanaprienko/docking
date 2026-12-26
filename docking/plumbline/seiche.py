"""Changes in the areas where protein and ligand surfaces meet.

Surge measures the response to a bounded force step. Seiche compares each
pose to other poses from the same search using the voting kernel. Ripple
repeats that comparison after the force step, using the same neighbors.
The extra measurements never enter the initial 128-pose selection.
"""

from functools import lru_cache

import numpy as np

from . import cove, nacre
from .basis import Terms


KINDS = ("surge", "seiche", "ripple")
TYPES = ("carbon", "other")
COMPONENTS = tuple(
    f"{surface}.{side}.{group}.{key}"
    for surface, columns in (("nacre", nacre.COLUMNS), ("cove", cove.COLUMNS))
    for side in ("ligand", "receptor")
    for group in TYPES
    for key in columns
)


def names(kind):
    if kind is None:
        return ()
    if kind not in KINDS:
        raise ValueError("Unknown surface response")
    return tuple(kind + "." + term for term in COMPONENTS)


def active(model):
    present = {k.partition(".")[0] for k in model.weights}.intersection(KINDS)
    if len(present) > 1:
        raise ValueError("Use a single surface response")
    return next(iter(present), None)


@lru_cache(maxsize=8)
def _layout(order):
    columns = {key: i for i, key in enumerate(order)}
    required = nacre.NAMES + cove.NAMES
    if len(columns) != len(order) or not set(required).issubset(columns):
        raise ValueError("Expected both complete surface measurements")
    return np.array([columns[k] for k in required])


def _deviation(values, kernel):
    """RMS change per contact type, including the candidate's own zero move."""
    n = len(values)
    k = np.asarray(kernel, dtype=float)
    if (
        k.shape != (n, n)
        or not np.isfinite(k).all()
        or np.any(k < 0)
        or not np.allclose(np.diag(k), 1.0)
        or not np.allclose(k, k.T)
    ):
        raise ValueError("Invalid neighborhood weights")
    k = k / k.sum(1, keepdims=True)
    # Avoid forming a separate n by n matrix for each surface measurement.
    x = values - values.mean(0)
    second = x * x
    v = second - 2.0 * x * (k @ x) + k @ second
    return np.maximum(v, 0.0)


def measure(kind, order, start, finish, kernel):
    """Keep carbon and remaining atom classes separate for both partners."""
    names(kind)
    if (
        kind is None
        or start.ndim != 2
        or start.shape != finish.shape
        or not len(start)
        or start.shape[1] != len(order)
    ):
        raise ValueError("Unexpected surface matrix")
    ids = _layout(tuple(order))
    a, b = (x[:, ids].astype(float) for x in (start, finish))
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite surface measurements")
    signed = kind == "surge"
    delta = b - a if signed else _deviation(a if kind == "seiche" else b, kernel)
    changes = delta.reshape(len(delta), 2, 2, 8, 6)
    channels = np.stack(
        [changes[:, :, :, group, :].sum(3) for group in (slice(2), slice(2, 8))],
        axis=3,
    )
    if not signed:
        np.sqrt(channels, out=channels)
    return channels.reshape(len(delta), -1).astype(np.float32)


def append(terms, kind, columns):
    extra = names(kind)
    if columns.shape != (len(terms.matrix), len(extra)):
        raise ValueError("Unexpected number of surface response columns")
    return Terms(terms.names + extra, np.column_stack([terms.matrix, columns]))
