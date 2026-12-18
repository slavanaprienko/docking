"""Strict chemical novelty and a bounded interaction model for live assay batches."""

import numpy as np
from scipy import sparse
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import threadpool_limits


PAIR_GATE = 2048
PAIR_MIN_SCAFFOLDS = 5
# A 2,048-square float64 Gram matrix occupies 32 MiB before solver workspaces.
PAIR_MAX_TRAINING_ROWS = 2048
NEIGHBOR_BLOCK = 64
NOVELTY_ROWS = 4096


def scaffold_group(core):
    return None if core.startswith('acyclic:') else core


def selected_fingerprints(rows, ends, load_shard):
    """Read the original binary features of shortlist rows, in shortlist order."""
    ordinals = np.array([row[2] for row in rows], dtype=np.int64)
    order = np.argsort(ordinals)
    sorted_ordinals = ordinals[order]
    shards = np.searchsorted(ends, sorted_ordinals, side='right')
    if not len(shards) or sorted_ordinals[0] < 0 or shards[-1] >= len(ends):
        raise ValueError('Invalid shortlisted fingerprint row index')
    bounds = np.r_[0, np.flatnonzero(shards[1:] != shards[:-1]) + 1, len(shards)]
    blocks = []
    for begin, stop in zip(bounds[:-1], bounds[1:], strict=True):
        shard = shards[begin]
        first = ends[shard - 1] if shard else 0
        source_ids, matrix = load_shard(int(shard))
        local = sorted_ordinals[begin:stop] - first
        if len(source_ids) != ends[shard] - first or any(
                source_ids[index] != rows[row][0] for index, row in zip(local, order[begin:stop], strict=True)):
            raise ValueError('Fingerprint shard changed while selecting the assay shortlist')
        blocks.append(matrix[local])
    ordered = blocks[0] if len(blocks) == 1 else sparse.vstack(blocks, format='csr')
    positions = np.empty_like(order)
    positions[order] = np.arange(len(order))
    return ordered[positions]


def novel_fingerprints(candidates, references):
    """Test Tanimoto < 11/20 exactly against every measured fingerprint."""
    allowed = np.arange(candidates.shape[0], dtype=np.intp)
    if not len(allowed) or references.shape[0] == 0:
        return allowed
    candidate_size = np.diff(candidates.indptr).astype(np.int32, copy=False)
    reference_size = np.diff(references.indptr).astype(np.int32, copy=False)
    for begin in range(0, references.shape[0], NEIGHBOR_BLOCK):
        stop = begin + NEIGHBOR_BLOCK
        dense = references[begin:stop].T.toarray(order='C').astype(np.int32, copy=False)
        keep = np.empty(len(allowed), dtype=bool)
        for first in range(0, len(allowed), NOVELTY_ROWS):
            positions = allowed[first:first + NOVELTY_ROWS]
            shared = candidates[positions] @ dense
            cards = candidate_size[positions, None] + reference_size[None, begin:stop]
            keep[first:first + len(positions)] = (31 * shared < 11 * cards).all(axis=1)
        allowed = allowed[keep]
        if not len(allowed):
            break
    return allowed


def pair_kernel(overlaps, left_sizes, right_sizes):
    """Dot products of distinct on-bit-pair features with per-molecule scaling."""
    def scale(sizes):
        result = np.zeros(len(sizes), dtype=np.float64)
        valid = sizes > 1
        result[valid] = 1.0 / np.sqrt(sizes[valid] - 1.0)
        return result

    value = overlaps.astype(np.float64, copy=True)
    value *= value - 1.0
    value *= scale(left_sizes)[:, None]
    value *= scale(right_sizes)[None, :]
    return value


def pair_logits(training, labels, candidates, classifier):
    sizes = np.diff(training.indptr)
    with threadpool_limits(limits=1):
        dense = training.T.toarray(order='C')
        gram = pair_kernel(training @ dense, sizes, sizes)
        gram.flat[::len(sizes) + 1] += 1.e-8
        root = cholesky(gram, lower=True, check_finite=False, overwrite_a=True)
        model = classifier().fit(root, labels)
        weights = solve_triangular(root.T, model.coef_[0], lower=False, check_finite=False)
        cross = pair_kernel(candidates @ dense, np.diff(candidates.indptr), sizes)
        scores = cross @ weights + model.intercept_[0]
    if not np.isfinite(scores).all():
        raise RuntimeError('Fitted pair ranking scores are not finite')
    return scores
