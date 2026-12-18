"""Select a fixed-score shortlist without evaluating every expensive score."""

from dataclasses import dataclass
from heapq import nsmallest

import numpy as np


@dataclass(frozen=True)
class Selection:
    indices: tuple[int, ...]
    queried: tuple[int, ...]
    unscored_winners: int
    waves: int


def _vector(values, name):
    result = np.asarray(values)
    if result.ndim != 1 or result.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a vector of integers")
    limit = np.iinfo(np.int64).max
    if result.dtype.kind == "u" and result.size and np.max(result) > limit:
        raise ValueError(f"{name} exceeds int64")
    return result.astype(np.int64, copy=False)


def _keys(base, span, ties):
    base = _vector(base, "base")
    upper = _vector(span, "span")
    n = len(base)
    if not n or len(upper) != n or len(ties) != n:
        raise ValueError("base, span and tie keys must have the same positive length")
    if np.any(upper < 0) or len(set(ties)) != n:
        raise ValueError("score intervals must be ordered and tie keys must be distinct")
    tie_order = np.empty(n, dtype=np.int64)
    for rank, index in enumerate(sorted(range(n), key=ties.__getitem__)):
        tie_order[index] = n - rank
    scale = n + 1
    bound = (np.iinfo(np.int64).max - n) // scale
    if int(base.min()) < -bound or int(base.max()) + int(upper.max()) > bound:
        raise ValueError("combined integer score exceeds the supported range")
    low = base * scale + tie_order
    return low, low + upper * scale, upper, scale


def select(base, span, ties, keep, score, *, prior=None, wave_size=8, ordered=False):
    """Select exact membership or order for a bounded additive score.

    score receives positional indices and returns an integer contribution for
    each. An unobserved contribution lies in [0, span[i]]. Existing observations
    can be supplied as prior; they are excluded from the number of new queries.
    For membership, the indices use current lower-bound order.
    """
    low, high, widths, scale = _keys(base, span, ties)
    n = len(low)
    if not 1 <= keep <= n or not 1 <= wave_size:
        raise ValueError("keep must be within the library and wave size must be positive")
    observed = widths == 0
    queried = []
    waves = 0

    def record(index, bonus):
        if not isinstance(index, (int, np.integer)) or not 0 <= index < n:
            raise ValueError("observation index is outside the library")
        if not isinstance(bonus, (int, np.integer)) or not 0 <= bonus <= widths[index]:
            raise ValueError(f"score contribution outside declared interval at index {index}")
        low[index] += int(bonus) * scale
        high[index] = low[index]
        observed[index] = True

    for index, bonus in (prior if prior is not None else {}).items():
        record(index, bonus)

    while True:
        lower_partition = np.argpartition(-low, keep - 1)
        winners = lower_partition[:keep]
        cutoff = int(low[winners].min())
        outside_upper = int(high[lower_partition[keep:]].max()) if keep < n else None
        certain_set = outside_upper is None or outside_upper < cutoff

        if certain_set:
            winners = winners[np.argsort(-low[winners], kind="stable")]
            if not ordered:
                break
            # An adjacent interval overlap is exactly an ordering ambiguity.
            positions = np.flatnonzero(low[winners[:-1]] <= high[winners[1:]])
            if not len(positions):
                break
            possible = np.unique(np.concatenate((winners[positions], winners[positions + 1])))
            candidates = possible[~observed[possible]]
        else:
            upper_cutoff = int(np.partition(high, n - keep - 1)[n - keep - 1])
            candidates = np.flatnonzero((high >= cutoff) & (low <= upper_cutoff) & ~observed)

        if not len(candidates):
            raise RuntimeError("selection remains unresolved after all ambiguous scores were observed")
        # The ambiguous candidates share the decision boundary. Favor the
        # interval center nearest this boundary, then the original tie key.
        order = nsmallest(wave_size, candidates, key=lambda i: (
            abs(int(low[i]) + int(high[i]) - 2 * cutoff), ties[i]))
        selected = list(map(int, order))
        values = list(score(selected))
        if len(values) != len(selected):
            raise ValueError("scorer returned the wrong number of results")
        for index, value in zip(selected, values, strict=True):
            record(index, value)
        queried.extend(selected)
        waves += 1

    return Selection(tuple(map(int, winners)), tuple(queried), int(np.count_nonzero(~observed[winners])), waves)


def offline_minimum(base, span, ties, true_contributions, keep, *, prior=()):
    """Minimum oracle calls for a separating-threshold membership certificate."""
    low, high, widths, scale = _keys(base, span, ties)
    truth = low + scale * _vector(true_contributions, "true contributions")
    n = len(low)
    if truth.shape != low.shape or not 1 <= keep <= n:
        raise ValueError("invalid full score vector or shortlist budget")
    order = np.argsort(-truth, kind="stable")
    if keep == n:
        return 0
    inactive = set(prior)
    # Any separating threshold must be above the top loser and at most the last
    # winner. For each winner/loser, a crossing changes the minimum call count
    # by one. Sweep crossings without visiting integer thresholds in between.
    begin = int(truth[order[keep]]) + 1
    end = int(truth[order[keep - 1]])
    changes = {}
    total = 0
    for pos, index in enumerate(order):
        if index in inactive or widths[index] == 0:
            continue
        win = pos < keep
        point = int((low if win else high)[index]) + 1
        total += (begin >= point) if win else (begin < point)
        if begin < point <= end:
            changes[point] = changes.get(point, 0) + (1 if win else -1)
    best = total
    for point in sorted(changes):
        total += changes[point]
        best = min(best, total)
    return int(best)
