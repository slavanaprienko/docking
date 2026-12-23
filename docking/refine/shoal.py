"""Learn which spatially supported candidate is most likely to be correct."""

import numpy as np

from . import precision, quay


def candidate_features(xyz, features, teacher, order):
    """Describe plausible candidates using their full archive neighborhood.

    The first five of Quay's last ten columns are the raw evidence,
    preference, atom, linear and site scores. The final five are their
    standardized counterparts. The teacher is a frozen Quay model.
    """
    evidence, preference, atom, linear, site = features[:, -10:-5].T
    correction = atom + linear + site
    native_score = evidence + correction
    combined = native_score + 1.6 * precision._scaled(teacher, .2)
    scores = np.column_stack((native_score, preference + correction, teacher, combined))
    standardized = np.column_stack([precision._scaled(column, .2) for column in scores.T])
    # Translation and atom correspondence are meaningful here: all candidates
    # place the same ordered ligand in the same pocket coordinate system.
    centered = (xyz - xyz.mean(axis=0)).reshape(len(xyz), -1).astype(np.float32)
    centered /= np.sqrt(np.float32(xyz.shape[1]))
    norm = np.square(centered).sum(axis=1)
    distance2 = np.maximum(norm[:, None] + norm[None, :] - 2 * (centered @ centered.T), 0)
    np.fill_diagonal(distance2, 0.)
    density = np.exp(-distance2 / (2 * .75 ** 2)).sum(1)
    weight = np.exp(standardized - standardized.max(0))
    independent_weight = weight / density[:, None] ** .55
    weight /= weight.sum(0)
    independent_weight /= independent_weight.sum(0)
    context = [np.log1p(density), standardized, scores]
    support = None
    for radius in (.75, 1.5, 3.):
        kernel = np.exp(-distance2 / (2 * radius ** 2))
        mass = kernel @ weight
        independent_mass = kernel @ independent_weight
        local_average = (kernel @ standardized) / kernel.sum(1, keepdims=True)
        context.extend((mass, independent_mass, local_average))
        if radius == 1.5:
            support = independent_mass[:, -1]
    rank = np.full(len(xyz), len(order), dtype=float)
    rank[order] = np.arange(len(order))
    # Give the reranker a diverse list and the strongest individual candidates
    # across the physical, template and neighborhood-based scores.
    candidates = np.unique(np.concatenate((order, np.argsort(-scores, axis=0, kind="stable")[:24].ravel(),
                                            np.argsort(-support, kind="stable")[:24])))
    values = np.column_stack((features, np.log1p(rank), *context))
    return candidates, np.ascontiguousarray(values[candidates], dtype=np.float32)


def decision_features(values, scores, control, best):
    """Compare the proposed replacement with the incumbent pose."""
    previous, proposed = values[control], values[best]
    relative = precision._scaled(scores, .2)
    confidence = (scores[control], scores[best], scores[best] - scores[control],
                  relative[control], relative[best], scores.std(), np.log1p(len(scores)))
    return np.asarray(np.r_[previous, proposed, proposed - previous, confidence], dtype=np.float32)


def choose(path, xyz, features, teacher, order, *, threshold):
    candidates, values = candidate_features(xyz, features, teacher, order)
    scores = quay.load(str(path)).predict(values, num_threads=1)
    control = int(np.searchsorted(candidates, order[0]))
    best = int(np.argmax(scores))
    selected = best if scores[best] - scores[control] >= threshold else control
    return int(candidates[selected])
