"""Replay the original control using its signed training-fold fits.

Numerical libraries can change the low bits of a refit. Require agreement of
the inputs, the five independently repeated fits and the serialized poses.
"""

from dataclasses import replace
import numpy as np

from research.quartz import pools
from research.tributary.kit import digest, sha, load

RANK = "99940e40426554b4e56c01c94766870c1cd0d34529d3983f1ca24811d269585e"
FORCE = "21f7653ef49081738c2f518ee54aac596d52a10f9b4f3930491ae52a213e21ea"


def roster(t, root):
    jobs, meta = pools.roster(t, root)
    src = root / "anchor"
    rank = src / "jade" / (pools.JADE + ".json")
    force = src / "eddy/weights.json"
    if sha(rank) != RANK or sha(force) != FORCE:
        raise ValueError("Unrecognized training-fold fits")
    a, b = load(rank)["folds"], load(force)
    for k, (fit, check) in enumerate(t.folds, 1):
        r = a[str(k)]
        if r["fit"] != digest(fit) or r["check"] != digest(check):
            raise ValueError("Changed training-fold assignment")
    repeated = []
    result = []
    for j in jobs:
        f = str(j.fold)
        v, w = np.array(a[f]["coefficients"]), np.array(b[f]["0.02"])
        repeated.append([np.abs(j.rank - v).max(), np.abs(j.force - w).max()])
        result.append(replace(j, rank=v, force=w))
    diff = np.max(repeated, axis=0)
    if not np.all(diff < [1e-6, 1e-10]):
        raise ValueError("Control refit differs materially")
    meta["anchor"] = dict(
        rank=RANK, force=FORCE, max_refit_delta=diff.tolist(), source=sha(__file__)
    )
    return result, meta


def verify(rebuilt, original):
    """Check SDF precision on every coordinate before any scoring."""
    if not np.allclose(rebuilt, original, rtol=0, atol=1e-10) or not np.array_equal(
        np.round(rebuilt, 4), np.round(original, 4)
    ):
        raise ValueError(
            f"Unmatched Jade baseline (max delta {np.max(np.abs(rebuilt - original))})"
        )
