"""Scaffold-grouped evaluation of frozen ligand scores and multi-target docking features."""

from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

ENDPOINTS = ("active", "strict_selective")
ARMS = ("frozen_ligand", "calibrated_ligand", "hybrid", "native")


def validate_split(folds, parents, scaffolds, groups):
    """Reject a parent, scaffold or chemical group assigned to multiple folds."""
    n = len(folds)
    if any(len(values) != n for values in (parents, scaffolds, groups)):
        raise ValueError("Split identifiers do not match matrix rows")
    if len(set(folds)) < 2:
        raise ValueError("At least two held folds are required")
    for label, values in (("parent", parents), ("scaffold", scaffolds), ("group", groups)):
        assignments = defaultdict(set)
        for value, fold in zip(values, folds, strict=True):
            if not len(str(value).strip()):
                raise ValueError(f"Empty {label} identifier")
            assignments[value].add(fold)
        if any(len(assigned) > 1 for assigned in assignments.values()):
            raise ValueError(f"Overlapping {label} across held folds")


def validate_davis_overlap(parents, scaffolds, davis_parents, davis_scaffolds):
    if set(parents).intersection(davis_parents):
        raise ValueError("A held parent is present in Davis training")
    if set(scaffolds).intersection(davis_scaffolds):
        raise ValueError("A held scaffold is present in Davis training")


def endpoint_labels(displacement):
    """Use strict thresholds, preserving rows masked in every target."""
    displacement = np.asarray(displacement, dtype=float)
    if displacement.ndim != 2 or displacement.shape[1] < 2 or np.isinf(displacement).any():
        raise ValueError("Expected a finite compound-by-target assay matrix with optional masked rows")
    hidden = np.isnan(displacement)
    if np.any(hidden.any(axis=1) != hidden.all(axis=1)):
        raise ValueError("Mask every target outcome for a held compound")
    active = displacement > 80
    inactive = displacement < 20
    # When focal is active it cannot contribute to the inactive count.
    selective = active & (inactive.sum(axis=1, keepdims=True) == displacement.shape[1] - 1)
    return {
        "active": np.where(hidden, np.nan, active),
        "strict_selective": np.where(hidden, np.nan, selective),
    }


def shuffle_receptors(native, rng):
    """Independently reroute target labels per compound, preserving each state's block."""
    permutations = np.array([rng.permutation(native.shape[1]) for _ in native])
    return native[np.arange(len(native))[:, None], permutations]


def _scale_training(features, held):
    values = features[~held]
    usable = np.isfinite(values)
    count = usable.sum(axis=0)
    center = np.divide(np.nansum(values, axis=0), count,
                       out=np.zeros(values.shape[1]), where=count > 0)
    centered = features - center
    variance = np.divide(np.nansum(centered[~held] ** 2, axis=0), count,
                         out=np.zeros(values.shape[1]), where=count > 0)
    scale = np.sqrt(variance)
    scale[scale == 0] = 1
    return np.where(np.isfinite(centered), centered / scale, 0.0)


def _logistic_scores(features, labels, held, c):
    standardized = _scale_training(features, held)
    train, query = standardized[~held], standardized[held]
    output = np.empty((len(query), labels.shape[1]))
    for target, observed in enumerate(labels[~held].T):
        if np.all(observed == observed[0]):
            output[:, target] = (observed.sum() + 0.5) / (len(observed) + 1)
        else:
            estimator = LogisticRegression(C=c, solver="lbfgs", max_iter=1000)
            estimator.fit(train, observed)
            output[:, target] = estimator.predict_proba(query)[:, 1]
    return output


def fit_fold(ligand, heavy, native, masked_displacement, held, shuffled=(), *, c=0.1):
    """Fit one fold from assays explicitly masked at every held compound."""
    ligand = np.asarray(ligand, dtype=float)
    heavy = np.asarray(heavy, dtype=float)
    native = np.asarray(native, dtype=float)
    held = np.asarray(held, dtype=bool)
    masked_displacement = np.asarray(masked_displacement, dtype=float)
    if ligand.ndim != 2 or native.ndim != 3 or native.shape[:2] != ligand.shape:
        raise ValueError("Docking block and frozen ligand score dimensions disagree")
    if native.shape[2] == 0 or heavy.shape != (len(ligand),) or held.shape != heavy.shape:
        raise ValueError("Expected a heavy count and fold flag for every compound with at least one state")
    if masked_displacement.shape != ligand.shape:
        raise ValueError("Assay matrix does not match docking and ligand targets")
    if not held.any() or held.all():
        raise ValueError("The held fold and training cohort must both be nonempty")
    if not np.isfinite(ligand).all() or not np.isfinite(heavy).all():
        raise ValueError("Frozen ligand features must be finite")
    if np.isinf(native).any() or any(np.isinf(state).any() or state.shape != native.shape for state in shuffled):
        raise ValueError("Docking features must be finite or missing")
    if not np.isnan(masked_displacement[held]).all() or not np.isfinite(masked_displacement[~held]).all():
        raise ValueError("Held labels must be masked across all targets and training labels must be finite")

    ligand_features = np.column_stack((ligand, heavy))
    outputs = {}
    for name, labels in endpoint_labels(masked_displacement).items():
        calibrated = _logistic_scores(ligand_features, labels, held, c)
        predictions = {
            "frozen_ligand": ligand[held],
            "calibrated_ligand": calibrated,
            "native": np.where(np.isfinite(native[held, :, 0]), -native[held, :, 0], np.finfo(float).min),
        }
        augmented = {"hybrid": native, **{f"shuffle_{i:02d}": state for i, state in enumerate(shuffled)}}
        for arm, matrix in augmented.items():
            features = np.column_stack((ligand_features, matrix.reshape(len(ligand), -1)))
            predictions[arm] = _logistic_scores(features, labels, held, c)
            missing = np.isnan(matrix[held]).all(axis=(1, 2))
            predictions[arm][missing] = calibrated[missing]
        outputs[name] = predictions
    return outputs


def summarize_scores(scores, truth, folds, targets, ids, budget=6):
    """Evaluate ranked out-of-fold forecasts and equal nominations in each fold."""
    if scores.shape != truth.shape or scores.shape != (len(ids), len(targets)):
        raise ValueError("Predictions and assay labels do not align")
    by_target = {}
    for i, name in enumerate(targets):
        labels = truth[:, i]
        values = scores[:, i]
        picked = []
        for fold in sorted(set(folds)):
            rows = np.flatnonzero(folds == fold)
            order = np.lexsort((ids[rows], -values[rows]))
            picked.extend(rows[order[:budget]])
        evaluable = labels.any() and not labels.all()
        by_target[name] = {
            "positives": int(labels.sum()),
            "average_precision": float(average_precision_score(labels, values)) if evaluable else None,
            "auroc": float(roc_auc_score(labels, values)) if evaluable else None,
            "hits": int(labels[picked].sum()),
            "nominations": len(picked),
        }
    eligible = [row for row in by_target.values() if row["average_precision"] is not None]
    return {
        "macro_average_precision": float(np.mean([row["average_precision"] for row in eligible])) if eligible else None,
        "macro_auroc": float(np.mean([row["auroc"] for row in eligible])) if eligible else None,
        "hits": sum(row["hits"] for row in by_target.values()),
        "nominations": sum(row["nominations"] for row in by_target.values()),
        "targets": by_target,
    }


def paired_bootstrap_ap(first, second, truth, groups, *, draws=2000, seed=672602):
    """Resample chemical groups intact, comparing macro AP on common evaluable targets."""
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=draws)[:, inverse]

    def ap_matrix(scores):
        aps = []
        for i, labels in enumerate(truth.T):
            if not labels.any() or labels.all():
                continue
            order = np.argsort(-scores[:, i], kind="stable")
            values = scores[order, i]
            starts = np.r_[0, 1 + np.flatnonzero(values[1:] != values[:-1])]
            positive_mass = np.add.reduceat(weights[:, order] * labels[order], starts, axis=1)
            total_mass = np.add.reduceat(weights[:, order], starts, axis=1)
            positive_total = positive_mass.sum(axis=1)
            cumulative_total = total_mass.cumsum(axis=1)
            precision = np.divide(positive_mass.cumsum(axis=1), cumulative_total,
                                  out=np.zeros_like(positive_mass, dtype=float), where=cumulative_total > 0)
            present = (positive_total > 0) & (positive_total < total_mass.sum(axis=1))
            aps.append(np.divide((positive_mass * precision).sum(axis=1), positive_total,
                                 out=np.full(draws, np.nan), where=present))
        if not aps:
            return np.full(draws, np.nan)
        stack = np.vstack(aps)
        count = np.isfinite(stack).sum(axis=0)
        return np.divide(np.nansum(stack, axis=0), count,
                         out=np.full(draws, np.nan), where=count > 0)

    delta = ap_matrix(first) - ap_matrix(second)
    available = delta[np.isfinite(delta)]
    return {"draws": int(len(available)),
            "interval95": np.quantile(available, (0.025, 0.975)).tolist() if len(available) else None}
