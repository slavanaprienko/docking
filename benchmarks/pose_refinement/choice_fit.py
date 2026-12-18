"""Choice LambdaRank feature rows, exact per-case weights, and fold fitting."""

from collections import Counter

import numpy as np

from .sampling import choice_examples


def sample(case, molecule, env_module, mode):
    examples = choice_examples(case, molecule)
    if not len(examples["labels"]):
        return None
    environment = env_module.AtomEnvironment.from_files(case.receptor, case.ligand, chain=None)
    ids, inverse = np.unique(examples["positions"], return_inverse=True)
    features = environment.transform(np.ascontiguousarray(case.poses[ids]), atom_names=case.names)
    if not np.isfinite(features).all() or np.max(np.abs(features)) >= 64000:
        raise ValueError(f"Invalid atom-environment features for {case.key}")
    atom = examples["null"] if mode == "shuffled" else examples["site"]
    return features.astype(np.float16)[inverse, atom], examples["labels"], examples["lengths"]


def parameters(fold):
    return dict(objective="lambdarank", metric="None", seed=1741 + fold, verbosity=-1,
                num_threads=1, deterministic=True, device_type="cpu", num_leaves=23,
                learning_rate=.06, max_depth=6, max_bin=63, min_data_in_leaf=240,
                feature_fraction=.72, lambda_l2=6., force_col_wise=True,
                lambdarank_truncation_level=6, label_gain=[0, 1])


def case_weights(groups, receptor_count):
    return 1. / (groups * np.sqrt(receptor_count))


def assemble(samples, roster, kept):
    receptors = Counter(row["component_id"] for row in roster)
    count = sum(len(y) for _, _, y, _ in samples)
    table = np.empty((count, len(kept)), dtype=np.float32)
    weights = np.empty(count, dtype=np.float32)
    labels = np.empty(count, dtype=np.int8)
    sizes = []
    start = 0
    for row, features, y, lengths in samples:
        end = start + len(y)
        if not len(lengths) or int(lengths.sum()) != len(y):
            raise ValueError("Invalid choice ranking groups")
        table[start:end] = features[:, kept]
        labels[start:end] = y
        sizes.extend(lengths.tolist())
        weights[start:end] = case_weights(len(lengths), receptors[row["component_id"]])
        start = end
    if not count:
        raise ValueError("No choice training examples")
    weights /= weights.mean()
    return table, weights, labels, sizes


def fit(samples, roster, env_module, fold, mode):
    import lightgbm as lgb

    if len(samples) != len(roster):
        raise ValueError("Choice fit requires every registered case in the training fold")
    kept = np.arange(len(env_module.FEATURE_NAMES))
    if mode == "no_competition":
        kept = np.setdiff1d(kept, env_module.COMPETITION_INDICES)
    matrix, weights, labels, sizes = assemble(samples, roster, kept)
    if len(sizes) <= 8000 or labels.min() != 0 or labels.max() != 1:
        raise ValueError("Training set has fewer groups or classes than the registered recipe")
    params = parameters(fold)
    data = lgb.Dataset(matrix, label=labels, weight=weights, group=sizes)
    model = lgb.train(params, data, num_boost_round=128)
    if model.num_feature() != len(kept) or model.current_iteration() != 128:
        raise ValueError("LightGBM did not fit the registered architecture")
    names = [env_module.FEATURE_NAMES[i] for i in kept]
    return model.model_to_string(), {
        "fold": fold, "mode": mode, "samples": len(labels), "positive": int(labels.sum()),
        "groups": len(sizes), "complexes": len(roster),
        "receptors": len({row["component_id"] for row in roster}), "params": params,
        "trees": model.current_iteration(), "indices": kept.tolist(),
        "feature_gain": {n: float(v)
                         for n, v in zip(names, model.feature_importance("gain"), strict=True)},
    }
